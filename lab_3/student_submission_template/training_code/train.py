from __future__ import annotations


import argparse
from pathlib import Path
import pickle

from aux import log_experiment, month_sine, read_table, trimester_sine
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler

BEST_LR_PARAMS = {
    "penalty": "l1",
    "solver": "liblinear",
    "C": 0.1,
    "class_weight": "balanced",
}


def compute_target_maps(X_tr: pd.DataFrame, Y_tr: np.ndarray, smoothing: float = 10.0):
  prior = float(np.mean(Y_tr))
  inter_tr = X_tr["Season"].astype(str) + "_" + X_tr["spatial_cluster"].astype(str)

  df_tmp = pd.DataFrame({
      "Season": X_tr["Season"].values,
      "spatial_cluster": X_tr["spatial_cluster"].values,
      "inter": inter_tr.values,
      "HAB": Y_tr,
  })

  season_map = {
      s: float((grp["HAB"].sum() + smoothing * prior) / (len(grp) + smoothing))
      for s, grp in df_tmp.groupby("Season")
  }
  cluster_map = {
      c: float((grp["HAB"].sum() + smoothing * prior) / (len(grp) + smoothing))
      for c, grp in df_tmp.groupby("spatial_cluster")
  }
  inter_map = {
      ic: float((grp["HAB"].sum() + smoothing * prior) / (len(grp) + smoothing))
      for ic, grp in df_tmp.groupby("inter")
  }

  return season_map, cluster_map, inter_map, prior


def apply_target_maps(
    X: pd.DataFrame,
    season_map: dict,
    cluster_map: dict,
    inter_map: dict,
    prior: float,
) -> pd.DataFrame:
  X_out = X.copy()
  inter_col = X_out["Season"].astype(str) + "_" + X_out["spatial_cluster"].astype(str)

  X_out["Season"] = X_out["Season"].map(season_map).fillna(prior).astype(float)
  X_out["spatial_cluster"] = X_out["spatial_cluster"].map(cluster_map).fillna(prior).astype(float)
  X_out["season_cluster_risk"] = inter_col.map(inter_map).fillna(prior).astype(float)
  return X_out


def build_feature_sets(
    df: pd.DataFrame,
    season_map: dict,
    cluster_map: dict,
    inter_map: dict,
    prior: float,
):
  hgb_drop = ["Date", "HAB", "Year", "Month", "Day", "YDOY"]
  df_hgb = df.copy()
  df_hgb["abs_UI"] = np.abs(df_hgb["UI"])
  df_hgb["chl_snr"] = df_hgb["CHL"] / (df_hgb["CHL_uncertainty"] + 1e-6)
  df_hgb["Doy"] = df_hgb["Date"].dt.dayofyear
  df_hgb = apply_target_maps(df_hgb, season_map, cluster_map, inter_map, prior)
  X_hgb = df_hgb.drop(columns=hgb_drop, errors="ignore").copy()
  hgb_cols = list(X_hgb.columns)

  df_lr = month_sine(df.copy())
  df_lr = trimester_sine(df_lr)

  for c in range(6):
    df_lr[f"cluster_{c}"] = (df_lr["spatial_cluster"] == c).astype(float)

  for s in ["Winter", "Spring", "Summer", "Fall"]:
    df_lr[f"season_{s}"] = (df_lr["Season"] == s).astype(float)

  doy = df_lr["Date"].dt.dayofyear
  df_lr["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)

  lr_drop = [
      "CHL",
      "CHL_uncertainty",
      "Date",
      "HAB",
      "Year",
      "Day",
      "Season",
      "spatial_cluster",
  ]
  X_lr = df_lr.drop(columns=lr_drop, errors="ignore").copy()

  binary_cols = [c for c in X_lr.columns if c.startswith(("cluster_", "season_"))]
  num_cols = [c for c in X_lr.columns if c not in binary_cols]

  return X_lr, num_cols, binary_cols, X_hgb, hgb_cols


def transform_lr_split(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    num_cols: list[str],
    binary_cols: list[str],
):
  scaler = StandardScaler()
  X_tr_mat = np.hstack([scaler.fit_transform(X_tr[num_cols]), X_tr[binary_cols].values])
  X_va_mat = np.hstack([scaler.transform(X_va[num_cols]), X_va[binary_cols].values])
  return X_tr_mat, X_va_mat, scaler


def apply_blend(p_lr: np.ndarray, p_hgb: np.ndarray, w_lr: float, mode: str) -> np.ndarray:
  eps = 1e-6
  p_lr_c = np.clip(p_lr, eps, 1.0 - eps)
  p_hgb_c = np.clip(p_hgb, eps, 1.0 - eps)

  if mode == "logit":
    logit_lr = np.log(p_lr_c / (1.0 - p_lr_c))
    logit_hgb = np.log(p_hgb_c / (1.0 - p_hgb_c))
    blended_logit = w_lr * logit_lr + (1.0 - w_lr) * logit_hgb
    return 1.0 / (1.0 + np.exp(-blended_logit))
  if mode == "geom":
    return (p_lr_c ** w_lr) * (p_hgb_c ** (1.0 - w_lr))
  return w_lr * p_lr + (1.0 - w_lr) * p_hgb


def _evaluate_hgb_in_blend(
    hgb_params: dict,
    prepared_folds: list,
    lr_oof: dict,
    y_va_dict: dict,
):
  val_years = list(lr_oof.keys())
  hgb_oof = {}
  hgb_scores = {}

  for yr, X_tr_hgb, Y_tr, X_va_hgb in prepared_folds:
    model = HistGradientBoostingClassifier(**hgb_params, random_state=42)
    model.fit(X_tr_hgb, Y_tr)
    hgb_oof[yr] = model.predict_proba(X_va_hgb)[:, 1]
    hgb_scores[yr] = roc_auc_score(y_va_dict[yr], hgb_oof[yr])

  best_local = None
  for w_lr in np.round(np.linspace(0.0, 1.0, 21), 2):
    for mode in ["logit", "geom", "raw"]:
      metrics_va = []
      for yr in val_years:
        p_blend = apply_blend(lr_oof[yr], hgb_oof[yr], float(w_lr), mode)
        metrics_va.append({
            "auc": roc_auc_score(y_va_dict[yr], p_blend),
            "ap": average_precision_score(y_va_dict[yr], p_blend),
            "brier": brier_score_loss(y_va_dict[yr], p_blend),
        })

      mean_auc = float(np.mean([m["auc"] for m in metrics_va]))
      if best_local is None or mean_auc > best_local["mean_auc"]:
        best_local = {
            "hgb_params": hgb_params,
            "mode": mode,
            "w_lr": float(w_lr),
            "mean_auc": mean_auc,
            "mean_ap": float(np.mean([m["ap"] for m in metrics_va])),
            "mean_brier": float(np.mean([m["brier"] for m in metrics_va])),
            "metrics_va": metrics_va,
            "hgb_scores": hgb_scores,
        }

  return best_local


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--data", required=True, type=Path)
  parser.add_argument("--output", required=True, type=Path)
  args = parser.parse_args()

  df = read_table(args.data)
  Y_all = df["HAB"].values
  years = df["Date"].dt.year.values

  val_years = [2016, 2018, 2019]
  lr_oof, y_va_dict, lr_scores = {}, {}, {}
  prepared_hgb_folds = []

  for yr in val_years:
    tr_idx = np.where(years < yr)[0]
    va_idx = np.where(years == yr)[0]
    y_va_dict[yr] = Y_all[va_idx]

    s_map, c_map, i_map, prior = compute_target_maps(df.iloc[tr_idx], Y_all[tr_idx])
    X_lr_fold, num_cols, binary_cols, X_hgb_fold, _ = build_feature_sets(
        df, s_map, c_map, i_map, prior
    )

    X_tr_lr, X_va_lr, _ = transform_lr_split(
        X_lr_fold.iloc[tr_idx], X_lr_fold.iloc[va_idx], num_cols, binary_cols
    )
    lr_model = LogisticRegression(**BEST_LR_PARAMS, max_iter=2000, random_state=42).fit(
        X_tr_lr, Y_all[tr_idx]
    )
    lr_oof[yr] = lr_model.predict_proba(X_va_lr)[:, 1]
    lr_scores[yr] = roc_auc_score(y_va_dict[yr], lr_oof[yr])

    prepared_hgb_folds.append(
        (yr, X_hgb_fold.iloc[tr_idx].copy(), Y_all[tr_idx], X_hgb_fold.iloc[va_idx].copy())
    )

  print(
      f"Fixed LR CV AUC: {np.mean(list(lr_scores.values())):.4f} | "
      + ", ".join(f"{yr}: {auc:.4f}" for yr, auc in lr_scores.items())
  )

  hgb_grid = list(
      ParameterGrid({
          "max_iter": [100, 200, 300],
          "learning_rate": [0.01, 0.03, 0.05, 0.1],
          "max_leaf_nodes": [4, 6, 8],
          "max_depth": [2, 3],
          "min_samples_leaf": [40, 60, 80, 100],
          "l2_regularization": [50, 100],
          "max_features": [0.6, 0.8, 1.0],
          "max_bins": [32, 64],
          "class_weight": [None, "balanced"],
      })
  )

  results = Parallel(n_jobs=-1)(
      delayed(_evaluate_hgb_in_blend)(params, prepared_hgb_folds, lr_oof, y_va_dict)
      for params in hgb_grid
  )

  winner = max(results, key=lambda r: r["mean_auc"])
  best_hgb_params = winner["hgb_params"]
  best_mode = winner["mode"]
  best_w_lr = winner["w_lr"]
  w_hgb = round(1.0 - best_w_lr, 2)

  print(
      f"\nWinning HGB inside Blend -> CV AUC: {np.mean(list(winner['hgb_scores'].values())):.4f} | "
      + ", ".join(f"{yr}: {auc:.4f}" for yr, auc in winner["hgb_scores"].items())
  )
  print(f"Best HGB Params: {best_hgb_params}")
  print(
      f"\nWinning Blend -> mode={best_mode}, w_lr={best_w_lr:.2f}, w_hgb={w_hgb:.2f}\n"
      f"  CV AUC:   {winner['mean_auc']:.4f} (+/- {np.std([m['auc'] for m in winner['metrics_va']]):.4f})\n"
      f"  CV AP:    {winner['mean_ap']:.4f} (+/- {np.std([m['ap'] for m in winner['metrics_va']]):.4f})\n"
      f"  CV Brier: {winner['mean_brier']:.4f} (+/- {np.std([m['brier'] for m in winner['metrics_va']]):.4f})"
  )

  for yr, m in zip(val_years, winner["metrics_va"]):
    print(f"  Year {yr} Blend | AUC: {m['auc']:.4f} | AP: {m['ap']:.4f} | Brier: {m['brier']:.4f}")

  # --- EXTERNAL HOLDOUT (TEST 2020) ---
  test_year = 2020
  tr_idx = np.where(years < test_year)[0]
  te_idx = np.where(years == test_year)[0]

  s_map_te, c_map_te, i_map_te, prior_te = compute_target_maps(df.iloc[tr_idx], Y_all[tr_idx])
  X_lr_te_all, num_cols, binary_cols, X_hgb_te_all, _ = build_feature_sets(
      df, s_map_te, c_map_te, i_map_te, prior_te
  )

  X_tr_lr, X_te_lr, _ = transform_lr_split(
      X_lr_te_all.iloc[tr_idx], X_lr_te_all.iloc[te_idx], num_cols, binary_cols
  )
  lr_test_model = LogisticRegression(**BEST_LR_PARAMS, max_iter=2000, random_state=42).fit(
      X_tr_lr, Y_all[tr_idx]
  )
  hgb_test_model = HistGradientBoostingClassifier(**best_hgb_params, random_state=42).fit(
      X_hgb_te_all.iloc[tr_idx], Y_all[tr_idx]
  )

  p_te_lr = lr_test_model.predict_proba(X_te_lr)[:, 1]
  p_te_hgb = hgb_test_model.predict_proba(X_hgb_te_all.iloc[te_idx])[:, 1]
  p_te_blend = apply_blend(p_te_lr, p_te_hgb, best_w_lr, best_mode)

  test_auc = roc_auc_score(Y_all[te_idx], p_te_blend)
  test_ap = average_precision_score(Y_all[te_idx], p_te_blend)
  test_brier = brier_score_loss(Y_all[te_idx], p_te_blend)

  print(f"\n====== EXTERNAL HOLDOUT EVALUATION (TEST {test_year}) ======")
  print(f"AUC Test {test_year}:   {test_auc:.4f}")
  print(f"AP Test {test_year}:    {test_ap:.4f}")
  print(f"Brier Test {test_year}: {test_brier:.4f}")

  PREPROCESSING_TAG = (
      "Joint Blend Tuning: LR(fixed) + HGB(smoothed target enc Season/cluster/inter, no ColumnTransformer)"
  )
  log_experiment(
      model_type=f"JointBlend_LR_{best_w_lr:.2f}_HGB_{w_hgb:.2f}_{best_mode}",
      preprocessing_tag=PREPROCESSING_TAG,
      val_auc=winner["mean_auc"],
      best_params={
          "w_lr": best_w_lr,
          "w_hgb": w_hgb,
          "blend_mode": best_mode,
          "holdout_2020_auc": round(float(test_auc), 4),
          "lr": BEST_LR_PARAMS,
          "hgb": best_hgb_params,
      },
  )

  # --- FINAL ARTIFACT (FULL TRAIN DATA) ---
  s_map_full, c_map_full, i_map_full, prior_full = compute_target_maps(df, Y_all)
  X_lr_full, num_cols, binary_cols, X_hgb_full, hgb_cols = build_feature_sets(
      df, s_map_full, c_map_full, i_map_full, prior_full
  )

  final_scaler = StandardScaler()
  X_full_lr_mat = np.hstack([
      final_scaler.fit_transform(X_lr_full[num_cols]),
      X_lr_full[binary_cols].values,
  ])
  final_lr = LogisticRegression(**BEST_LR_PARAMS, max_iter=2000, random_state=42).fit(
      X_full_lr_mat, Y_all
  )
  final_hgb = HistGradientBoostingClassifier(**best_hgb_params, random_state=42).fit(
      X_hgb_full, Y_all
  )

  model_artifact = {
      "lr_model": final_lr,
      "hgb_model": final_hgb,
      "w_lr": best_w_lr,
      "blend_mode": best_mode,
      "lr_scaler": final_scaler,
      "lr_num_cols": num_cols,
      "lr_binary_cols": binary_cols,
      "hgb_cols": hgb_cols,
      "season_map": s_map_full,
      "cluster_map": c_map_full,
      "inter_map": i_map_full,
      "target_prior": prior_full,
  }

  args.output.parent.mkdir(parents=True, exist_ok=True)
  with open(args.output, "wb") as f:
    pickle.dump(model_artifact, f)


if __name__ == "__main__":
  main()
# python train.py --data ../../data/classification_task1_train.csv --output ../best_model/model.pkl

