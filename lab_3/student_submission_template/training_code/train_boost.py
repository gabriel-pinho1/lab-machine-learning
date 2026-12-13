from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from aux import log_experiment, read_table
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import ParameterGrid


def prepare_split(
    X: pd.DataFrame,
    Y: pd.Series,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
):
    return (
        X.iloc[train_idx].copy(),
        Y.iloc[train_idx].values,
        X.iloc[val_idx].copy(),
        Y.iloc[val_idx].values,
    )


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


def _evaluate_params(params: dict, folds: list):
    val_metrics = {}
    train_scores = {}

    for year, X_tr, Y_tr, X_va, Y_va in folds:
        s_map, c_map, i_map, prior = compute_target_maps(X_tr, Y_tr)
        X_tr_enc = apply_target_maps(X_tr, s_map, c_map, i_map, prior)
        X_va_enc = apply_target_maps(X_va, s_map, c_map, i_map, prior)

        model = HistGradientBoostingClassifier(
            **params,
            random_state=42,
        )
        model.fit(X_tr_enc, Y_tr)

        y_prob_va = model.predict_proba(X_va_enc)[:, 1]
        y_prob_tr = model.predict_proba(X_tr_enc)[:, 1]

        val_metrics[year] = {
            "auc": roc_auc_score(Y_va, y_prob_va),
            "ap": average_precision_score(Y_va, y_prob_va),
            "brier": brier_score_loss(Y_va, y_prob_va),
        }
        train_scores[year] = roc_auc_score(Y_tr, y_prob_tr)

    mean_val_auc = float(np.mean([m["auc"] for m in val_metrics.values()]))
    mean_train_score = float(np.mean(list(train_scores.values())))

    return (
        params,
        mean_val_auc,
        {
            "val_metrics": val_metrics,
            "train_scores": train_scores,
            "mean_train": mean_train_score,
        },
    )


def tune_hyperparameters_boost(folds: list, param_grid: list, n_jobs: int = -1):
    results = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_params)(params, folds) for params in param_grid
    )
    best_params, best_score, best_details = max(results, key=lambda r: r[1])
    return best_params, best_score, best_details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)

    df["abs_UI"] = np.abs(df["UI"])
    df["chl_snr"] = df["CHL"] / (df["CHL_uncertainty"] + 1e-6)
    doy = df["Date"].dt.dayofyear
    df["Doy"] = doy

    Y_all = df["HAB"]
    X_all = df.drop(columns=["Date", "HAB", "Year", "Month", "Day", "YDOY"])
    years = df["Date"].dt.year.values

    PREPROCESSING_TAG = (
        "native CHL NaNs + smoothed target encoding (Season, cluster, Season_cluster) + "
        "drop Year/Month/Day/YDOY + add doy + abs_UI + chl_snr"
    )

    param_grid = list(
        ParameterGrid({
            "max_iter": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_leaf_nodes": [4, 7, 12],
            "max_depth": [2, 3, 4],
            "min_samples_leaf": [40, 60, 80, 100],
            "l2_regularization": [50, 100],
            "max_features": [0.6, 0.7, 0.8, 0.9],
            "max_bins": [32, 64],
            "class_weight": [None, "balanced"],
        })
    )

    val_years = [2016, 2018, 2019]
    inner_folds = [
        (
            yr,
            *prepare_split(
                X_all,
                Y_all,
                np.where(years < yr)[0],
                np.where(years == yr)[0],
            ),
        )
        for yr in val_years
    ]

    best_params, mean_val_auc, best_details = tune_hyperparameters_boost(
        inner_folds, param_grid
    )

    print("\n" + "=" * 50)
    print("Cross Validation results")
    print(f"Best hyperparameters: {best_params}")
    print(f"Average AUC training: {best_details['mean_train']:.4f}")

    mean_ap = np.mean([m["ap"] for m in best_details["val_metrics"].values()])
    mean_brier = np.mean([m["brier"] for m in best_details["val_metrics"].values()])

    print(
        f"Average validation AUC:   {mean_val_auc:.4f} (+/- {np.std([m['auc'] for m in best_details['val_metrics'].values()]):.4f})\n"
        f"Average validation AP:    {mean_ap:.4f} (+/- {np.std([m['ap'] for m in best_details['val_metrics'].values()]):.4f})\n"
        f"Average validation Brier: {mean_brier:.4f} (+/- {np.std([m['brier'] for m in best_details['val_metrics'].values()]):.4f})"
    )

    print("\nDetails by validation year:")
    for yr, metrics in best_details["val_metrics"].items():
        train_auc = best_details["train_scores"][yr]
        print(
            f"  Year {yr} | Train AUC: {train_auc:.4f} -> Val AUC: {metrics['auc']:.4f} | "
            f"AP: {metrics['ap']:.4f} | Brier: {metrics['brier']:.4f}"
        )

    # --- TESTE 2020 ---
    test_year = 2020
    X_tr_test, Y_tr_test, X_te, Y_te = prepare_split(
        X_all, Y_all, np.where(years < test_year)[0], np.where(years == test_year)[0]
    )

    s_map_te, c_map_te, i_map_te, prior_te = compute_target_maps(X_tr_test, Y_tr_test)
    X_tr_test_enc = apply_target_maps(X_tr_test, s_map_te, c_map_te, i_map_te, prior_te)
    X_te_enc = apply_target_maps(X_te, s_map_te, c_map_te, i_map_te, prior_te)

    final_test_model = HistGradientBoostingClassifier(
        **best_params,
        random_state=42,
    )
    final_test_model.fit(X_tr_test_enc, Y_tr_test)

    test_prob = final_test_model.predict_proba(X_te_enc)[:, 1]
    print(f"\n====== AVALIAÇÃO EXTERNA (TESTE {test_year}) ======")
    print(f"AUC Teste {test_year}:   {roc_auc_score(Y_te, test_prob):.4f}")
    print(f"AP Teste {test_year}:    {average_precision_score(Y_te, test_prob):.4f}")
    print(f"Brier Teste {test_year}: {brier_score_loss(Y_te, test_prob):.4f}\n")

    log_experiment(
        model_type="HistGradientBoostingClassifier",
        preprocessing_tag=PREPROCESSING_TAG,
        val_auc=mean_val_auc,
        best_params=best_params,
    )

    # --- TREINO FINAL ---
    s_map_full, c_map_full, i_map_full, prior_full = compute_target_maps(X_all, Y_all.values)
    X_all_enc = apply_target_maps(X_all, s_map_full, c_map_full, i_map_full, prior_full)

    final_model = HistGradientBoostingClassifier(
        **best_params,
        random_state=42,
    )
    final_model.fit(X_all_enc, Y_all.values)

    model_artifact = {
        "model": final_model,
        "season_map": s_map_full,
        "cluster_map": c_map_full,
        "inter_map": i_map_full,
        "target_prior": prior_full,
        "cols": list(X_all_enc.columns),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)


if __name__ == "__main__":
    main()