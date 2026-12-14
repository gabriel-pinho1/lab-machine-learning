'''from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from aux import flag_chl, log_experiment, read_table, rolling_averages, missing_value_count
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def prepare_split(
    X: pd.DataFrame,
    Y: pd.Series,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    num_cols: list[str],
    binary_cols: list[str],
):
  X_tr, Y_tr = X.iloc[train_idx].copy(), Y.iloc[train_idx].copy()
  X_val, Y_val = X.iloc[val_idx].copy(), Y.iloc[val_idx].copy()

  num_scaler = StandardScaler()
  X_tr_num = num_scaler.fit_transform(X_tr[num_cols])
  X_val_num = num_scaler.transform(X_val[num_cols])

  sat_prefixes = (
          "CHL", "DIATO", "DINO", "HAPTO", "GREEN",
          "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO",
      )
  chl_cols = [c for c in X_tr.columns if c.startswith(sat_prefixes)]
  if chl_cols:
    chl_scaler = StandardScaler()
    X_tr_chl = np.nan_to_num(chl_scaler.fit_transform(X_tr[chl_cols]), nan=0.0)
    X_val_chl = np.nan_to_num(chl_scaler.transform(X_val[chl_cols]), nan=0.0)

    X_tr_mat = np.hstack([X_tr_chl, X_tr_num, X_tr[binary_cols].values])
    X_val_mat = np.hstack([X_val_chl, X_val_num, X_val[binary_cols].values])
  else:
    X_tr_mat = np.hstack([X_tr_num, X_tr[binary_cols].values])
    X_val_mat = np.hstack([X_val_num, X_val[binary_cols].values])

  return X_tr_mat, Y_tr.values, X_val_mat, Y_val.values


def tune_class_multipliers_grid(y_true: np.ndarray, y_probs: np.ndarray) -> np.ndarray:
    masks = [y_true == c for c in range(4)]
    counts = [m.sum() for m in masks]

    def fast_bacc(preds: np.ndarray) -> float:
        return sum((preds[m] == c).sum() / counts[c] for c, m in enumerate(masks) if counts[c] > 0) / 4.0

    best_w = np.array([1.0, 1.0, 1.0, 1.0])
    best_score = fast_bacc(np.argmax(y_probs, axis=1))

    grid_1 = np.geomspace(0.5, 8.0, 15)
    for w1 in grid_1:
        for w2 in grid_1:
            for w3 in grid_1:
                w = np.array([1.0, w1, w2, w3])
                score = fast_bacc(np.argmax(y_probs * w, axis=1))
                if score > best_score:
                    best_score, best_w = score, w

    for w1 in np.linspace(best_w[1] * 0.65, best_w[1] * 1.35, 11):
        for w2 in np.linspace(best_w[2] * 0.65, best_w[2] * 1.35, 11):
            for w3 in np.linspace(best_w[3] * 0.65, best_w[3] * 1.35, 11):
                w = np.array([1.0, w1, w2, w3])
                score = fast_bacc(np.argmax(y_probs * w, axis=1))
                if score > best_score:
                    best_score, best_w = score, w

    return best_w


def _evaluate_params(params: dict, folds: list):
  oof_true, oof_probs, train_scores = [], [], {}

  for year, X_tr, Y_tr, X_va, Y_va in folds:
    model = MLPClassifier(**params, max_iter=20000, random_state=42)
    model.fit(X_tr, Y_tr)

    oof_true.append(Y_va)
    oof_probs.append(model.predict_proba(X_va))
    train_scores[year] = balanced_accuracy_score(Y_tr, model.predict(X_tr))

  y_true_oof = np.concatenate(oof_true)
  y_probs_oof = np.concatenate(oof_probs, axis=0)

  raw_oof_bacc = balanced_accuracy_score(y_true_oof, np.argmax(y_probs_oof, axis=1))
  multipliers = tune_class_multipliers_grid(y_true_oof, y_probs_oof)
  tuned_oof_bacc = balanced_accuracy_score(
      y_true_oof, np.argmax(y_probs_oof * multipliers, axis=1)
  )

  return (
      params,
      tuned_oof_bacc,
      {
          "raw_oof_bacc": raw_oof_bacc,
          "mean_train": np.mean(list(train_scores.values())),
          "multipliers": multipliers,
          "y_true_oof": y_true_oof,
          "y_probs_oof": y_probs_oof,
      },
  )


def tune_hyperparameters_nn(folds: list, param_grid: list, n_jobs: int = -1):
  results = Parallel(n_jobs=n_jobs)(
      delayed(_evaluate_params)(params, folds) for params in param_grid
  )
  return max(results, key=lambda r: r[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    df = rolling_averages(df)


    sat_prefixes = (
        "CHL", "DIATO", "DINO", "HAPTO", "GREEN",
        "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO",
    )

    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df[f"season_{s}"] = (df["Season"] == s).astype(float)

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df = flag_chl(df)


    keep_lags = tuple(f"_lag{i}" for i in range(50))

    noisy_cols = [
    c for c in df.columns
    if ("_uncertainty" in c )
    or (c.startswith(sat_prefixes) and "_lag" in c and not c.endswith(keep_lags) )
    ]
    

    Y_all = df["PN"]
    X_all = df.drop(
        columns=["Date", "PN", "Year", "Month", "Day", "Season", "spatial_cluster"] + noisy_cols
    )
    X_all = missing_value_count(X_all)
    years = df["Date"].dt.year.values

    PREPROCESSING_TAG = (
        "flag CHL + drop Year + drop Month + drop Day + "
        "replace Season + replace cluster + drop uncertainty   + rolling average 30 + rolling average 7 + early stopping"
        " missing value count"
    )

    sat_prefixes = (
        "CHL", "DIATO", "DINO", "HAPTO", "GREEN",
        "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO",
    )
    binary_cols = [
        c for c in X_all.columns if c.startswith(("cluster_", "season_", "CHL_flag"))
    ]
    chl_cols = [
        c for c in X_all.columns if c.startswith(sat_prefixes) and c not in binary_cols
    ]
    num_cols = [c for c in X_all.columns if c not in binary_cols + chl_cols]

    param_grid = list(
        ParameterGrid({
            "hidden_layer_sizes": [(4,), (8,), (16,), (32,), (32, 16), (8, 4)],
            "activation": ["relu", "tanh"],
            "solver": ["adam"],
            "alpha": [0.001, 0.01, 0.1, 1.0, 10, 100],
            "early_stopping": [True]
        })
    )

    val_years = [2016, 2017, 2018, 2019]
    inner_folds = [
        (
            yr,
            *prepare_split(
                X_all,
                Y_all,
                np.where(years < yr)[0],
                np.where(years == yr)[0],
                num_cols,
                binary_cols,
            ),
        )
        for yr in val_years
    ]

    best_params, mean_val_bacc, best_details = tune_hyperparameters_nn(
        inner_folds, param_grid
    )
    best_multipliers = best_details["multipliers"]
    y_true_oof = best_details["y_true_oof"]
    y_pred_oof_tuned = np.argmax(best_details["y_probs_oof"] * best_multipliers, axis=1)
    labels = [0, 1, 2, 3]

    print("Cross Validation results")
    print(f"Best hyperparameters: {best_params}")
    print(f"Learned multipliers: {np.round(best_multipliers, 3)}")
    print(
        f"Average bacc training: {best_details['mean_train']:.4f} (to avoid"
        " memorization)"
    )
    print(f"Raw pooled validation bacc: {best_details['raw_oof_bacc']:.4f}")
    print(f"Tuned pooled validation bacc: {mean_val_bacc:.4f}")

    print("\n--- Validation OOF Confusion Matrix (Tuned Recall / Row-Normalized) ---")
    print(pd.DataFrame(
    confusion_matrix(y_true_oof, y_pred_oof_tuned, labels=labels, normalize="true"),
    index=[f"True_{i}" for i in labels],
    columns=[f"Pred_{i}" for i in labels],
    ).round(3), "\n")

    test_year = 2020
    X_tr_test, Y_tr_test, X_te, Y_te = prepare_split(
        X_all,
        Y_all,
        np.where(years < test_year)[0],
        np.where(years == test_year)[0],
        num_cols,
        binary_cols,
    )

    final_test_model = MLPClassifier(
        **best_params, max_iter=20000, random_state=42
    )
    final_test_model.fit(X_tr_test, Y_tr_test)
    probs_2020 = final_test_model.predict_proba(X_te)
    y_te_pred = np.argmax(probs_2020 * best_multipliers, axis=1)
    test_bacc = balanced_accuracy_score(Y_te, y_te_pred)

    print(f"\n Test year {test_year}")
    print(f"bacc Test {test_year}: {test_bacc:.4f}")

    log_experiment(
        model_type="MLPClassifier",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=mean_val_bacc,
        best_params=best_params,
    )

    # Refit scalers and model on the full dataset (including 2020) before saving
    final_scaler = StandardScaler()
    X_full_num = final_scaler.fit_transform(X_all[num_cols])

    if chl_cols:
        final_chl_scaler = StandardScaler()
        X_full_chl = np.nan_to_num(
        final_chl_scaler.fit_transform(X_all[chl_cols]), nan=0.0
    )
        X_full_mat = np.hstack([X_full_chl, X_full_num, X_all[binary_cols].values])
    else:
        final_chl_scaler = None
        X_full_mat = np.hstack([X_full_num, X_all[binary_cols].values])

    final_model = MLPClassifier(**best_params, max_iter=20000, random_state=42)
    final_model.fit(X_full_mat, Y_all.values)

    model_artifact = {
        "model": final_model,
        "scaler": final_scaler,
        "chl_scaler": final_chl_scaler,
        "cols": chl_cols + num_cols + binary_cols,
        "num_cols": num_cols,
        "binary_cols": binary_cols,
        "chl_cols": chl_cols,
        "class_multipliers": best_multipliers,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)


if __name__ == "__main__":
    main()

    # python train_NN.py --data ../../data/classification_task2_train.csv --output ../best_model/model_NN.pkl'''


from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import time

from aux import log_experiment, month_sine, read_table, trimester_sine
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def engineer_features_nn(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    # Copy of original data
    df = df.copy()

    # Cyclical calendar features (sin/cos pairs prevent artificial jumps at year boundaries)
    df = month_sine(df)
    df = trimester_sine(df)

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["YDOY_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # One-hot encoding for spatial cluster and season
    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df[f"season_{s}"] = (df["Season"] == s).astype(float)

    # Binary validity flags indicate whether satellite observations were available on the target day
    df["CHL_valid"] = df["CHL_lag0"].notna().astype(float)
    df["PHYTO_valid"] = df["DIATO_lag0"].notna().astype(float)

    # Relevant biological variables without the duplicated NANO and PICO columns (r = 1.0)
    bio_vars = ["CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO"]

    # Rolling means (7, 15, 30 days) and 30-day valid observation counts
    new_features = {}
    for var in bio_vars:
        cols_7 = [f"{var}_lag{i}" for i in range(8) if f"{var}_lag{i}" in df.columns]
        cols_15 = [f"{var}_lag{i}" for i in range(16) if f"{var}_lag{i}" in df.columns]
        cols_30 = [f"{var}_lag{i}" for i in range(31) if f"{var}_lag{i}" in df.columns]

        new_features[f"{var}_mean7"] = df[cols_7].mean(axis=1)
        new_features[f"{var}_mean15"] = df[cols_15].mean(axis=1)
        new_features[f"{var}_mean30"] = df[cols_30].mean(axis=1)

    chl_cols_30 = [f"CHL_lag{i}" for i in range(31) if f"CHL_lag{i}" in df.columns]
    phyto_cols_30 = [f"DIATO_lag{i}" for i in range(31) if f"DIATO_lag{i}" in df.columns]
    new_features["CHL_valid_count30"] = df[chl_cols_30].notna().sum(axis=1).astype(float)
    new_features["PHYTO_valid_count30"] = df[phyto_cols_30].notna().sum(axis=1).astype(float)

    # Physical and biological interaction features
    new_features["CHL_x_DIATO"] = new_features["CHL_mean7"] * new_features["DIATO_mean7"]
    if "SST_lag0" in df.columns and "SST_lag7" in df.columns:
        new_features["SST_diff_7"] = df["SST_lag0"] - df["SST_lag7"]
    ui_cols_15 = [f"UI_lag{i}" for i in range(16) if f"UI_lag{i}" in df.columns]
    if ui_cols_15:
        new_features["UI_sum_15"] = df[ui_cols_15].sum(axis=1)

    df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)

    # Drop uncertainties, exact duplicates (NANO/PICO), and sparse biological lags > 0
    # Removing redundant inputs prevents the MLP input layer from memorizing noise
    cols_to_drop = []
    for c in df.columns:
        if "_uncertainty" in c:
            cols_to_drop.append(c)
        elif c.startswith(("NANO_", "PICO_")):
            cols_to_drop.append(c)
        elif "_lag" in c:
            lag_num = int(c.split("_lag")[1])
            if not c.startswith(("SST_", "UI_")) and lag_num > 0:
                cols_to_drop.append(c)

    meta_cols = ["Date", "PN", "Year", "Month", "Day", "YDOY", "Season", "spatial_cluster"]
    all_drop = set(cols_to_drop + meta_cols)
    X = df.drop(columns=[c for c in all_drop if c in df.columns])

    # Group columns explicitly by scaling behavior so train/val/inference order never drifts:
    # - binary_cols: already 0/1 flags, left unscaled
    # - bio_cols: contain NaNs, standardized on observed values and imputed with 0.0 (mean)
    # - num_cols: complete physical/calendar features, standardized with StandardScaler
    bio_prefixes = ("CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO")
    binary_cols = [
        c for c in X.columns if c.startswith(("cluster_", "season_", "CHL_valid", "PHYTO_valid"))
        and not c.endswith("count30")
    ]
    bio_cols = [c for c in X.columns if c.startswith(bio_prefixes) and c not in binary_cols]
    num_cols = [c for c in X.columns if c not in binary_cols + bio_cols]

    return X, bio_cols, num_cols, binary_cols


def prepare_split(
    X: pd.DataFrame,
    Y: pd.Series,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    bio_cols: list[str],
    num_cols: list[str],
    binary_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Fits scalers strictly on training folds to prevent data leakage
    X_tr, Y_tr = X.iloc[train_idx], Y.iloc[train_idx]
    X_val, Y_val = X.iloc[val_idx], Y.iloc[val_idx]

    num_scaler = StandardScaler()
    X_tr_num = num_scaler.fit_transform(X_tr[num_cols])
    X_val_num = num_scaler.transform(X_val[num_cols])

    bio_scaler = StandardScaler()
    # After standardization, missing satellite values become 0.0 (the training mean)
    X_tr_bio = np.nan_to_num(bio_scaler.fit_transform(X_tr[bio_cols]), nan=0.0)
    X_val_bio = np.nan_to_num(bio_scaler.transform(X_val[bio_cols]), nan=0.0)

    X_tr_mat = np.hstack([X_tr_bio, X_tr_num, X_tr[binary_cols].values])
    X_val_mat = np.hstack([X_val_bio, X_val_num, X_val[binary_cols].values])

    return X_tr_mat, Y_tr.values, X_val_mat, Y_val.values


def selection_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    bacc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return 0.85 * bacc + 0.15 * macro_f1


def _fast_bacc_from_masks(
    preds: np.ndarray,
    class_masks: list[np.ndarray],
    class_counts: np.ndarray,
) -> float:
    recalls = [
        np.sum(preds[m] == c) / class_counts[c]
        for c, m in enumerate(class_masks)
        if class_counts[c] > 0
    ]
    return float(np.mean(recalls))


def tune_calibrated_multipliers(
    y_true: np.ndarray,
    y_probs: np.ndarray,
) -> tuple[float, np.ndarray]:
    # Same bounded calibration grid [0.9, 6.0] used in RF/HGB/Blend for fair comparison
    class_masks = [y_true == c for c in range(4)]
    class_counts = np.array([np.sum(m) for m in class_masks], dtype=float)

    best_gamma = 1.0
    best_w = np.array([1.0, 1.0, 1.0, 1.0])
    best_score = _fast_bacc_from_masks(np.argmax(y_probs, axis=1), class_masks, class_counts)

    grid_1 = np.geomspace(0.9, 6.0, 13)

    for gamma in [0.6, 0.8, 1.0]:
        scaled = np.power(np.clip(y_probs, 1e-6, 1.0), gamma)

        def _eval_w1_slice(w1: float) -> tuple[float, np.ndarray]:
            local_score = -1.0
            local_w = np.array([1.0, w1, 1.0, 1.0])
            for w2 in grid_1:
                for w3 in grid_1:
                    w = np.array([1.0, w1, w2, w3])
                    preds = np.argmax(scaled * w, axis=1)
                    score = _fast_bacc_from_masks(preds, class_masks, class_counts)
                    if score > local_score:
                        local_score = score
                        local_w = w
            return local_score, local_w

        results = Parallel(n_jobs=-1)(delayed(_eval_w1_slice)(w1) for w1 in grid_1)
        for score, w in results:
            if score > best_score:
                best_score = score
                best_gamma = gamma
                best_w = w

    scaled_best = np.power(np.clip(y_probs, 1e-6, 1.0), best_gamma)
    fine_w1 = np.linspace(max(0.9, best_w[1] * 0.8), min(6.0, best_w[1] * 1.2), 9)
    fine_w2 = np.linspace(max(0.9, best_w[2] * 0.8), min(6.0, best_w[2] * 1.2), 9)
    fine_w3 = np.linspace(max(0.9, best_w[3] * 0.8), min(6.0, best_w[3] * 1.2), 9)

    def _eval_fine_slice(w1: float) -> tuple[float, np.ndarray]:
        local_score = -1.0
        local_w = np.array([1.0, w1, best_w[2], best_w[3]])
        for w2 in fine_w2:
            for w3 in fine_w3:
                w = np.array([1.0, w1, w2, w3])
                preds = np.argmax(scaled_best * w, axis=1)
                score = _fast_bacc_from_masks(preds, class_masks, class_counts)
                if score > local_score:
                    local_score = score
                    local_w = w
        return local_score, local_w

    fine_results = Parallel(n_jobs=-1)(delayed(_eval_fine_slice)(w1) for w1 in fine_w1)
    for score, w in fine_results:
        if score > best_score:
            best_score = score
            best_w = w

    return best_gamma, best_w


def run_aligned_mlp_cv(
    folds: list,
    random_state: int = 42,
):
    # early_stopping=False prevents sklearn from taking random 10% internal splits across time
    # Regularization is controlled deterministically through L2 penalty (alpha) and compact architectures
    param_grid = list(
        ParameterGrid({
            "hidden_layer_sizes": [(8,), (16,), (32,), (16, 8), (8, 4)],
            "activation": ["tanh", "relu"],
            "solver": ["adam"],
            "alpha": [0.1, 1.0, 5.0, 20.0],
            "early_stopping": [False],
        })
    )

    def _eval_params(params: dict):
        oof_true, oof_pred, oof_probs, oof_clusters, train_scores = [], [], [], [], []

        for yr, X_tr, Y_tr, X_va, Y_va, va_clusters in folds:
            model = MLPClassifier(**params, max_iter=1500, random_state=random_state)
            model.fit(X_tr, Y_tr)

            oof_true.append(Y_va)
            oof_pred.append(model.predict(X_va))
            oof_probs.append(model.predict_proba(X_va))
            oof_clusters.append(va_clusters)
            train_scores.append(balanced_accuracy_score(Y_tr, model.predict(X_tr)))

        y_t = np.concatenate(oof_true)
        y_p = np.concatenate(oof_pred)
        c_all = np.concatenate(oof_clusters)

        # Evaluate hyperparameter selection using the exact same 4-cluster mean as RF and HGB
        cluster_scores = []
        for c_id in [0, 2, 4, 5]:
            mask = c_all == c_id
            if np.sum(mask) > 0:
                cluster_scores.append(selection_metric(y_t[mask], y_p[mask]))

        mean_cluster_score = float(np.mean(cluster_scores))
        return (
            mean_cluster_score,
            params,
            float(np.mean(train_scores)),
            y_t,
            np.concatenate(oof_probs, axis=0),
        )

    results = Parallel(n_jobs=-1)(delayed(_eval_params)(p) for p in param_grid)
    _, best_params, mean_train_bacc, y_true_oof, y_probs_oof = max(results, key=lambda r: r[0])

    best_gamma, best_multipliers = tune_calibrated_multipliers(y_true_oof, y_probs_oof)
    return best_params, mean_train_bacc, y_true_oof, y_probs_oof, best_gamma, best_multipliers


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    Y_all = df["PN"]
    clusters_all = df["spatial_cluster"].values
    X_all, bio_cols, num_cols, binary_cols = engineer_features_nn(df)

    # Identical validation years [2016, 2018, 2019] used across RF, HGB, and Blend
    years = df["Date"].dt.year.values
    val_years = [2016, 2018, 2019]
    inner_folds = []
    for yr in val_years:
        tr_idx = np.where(years < yr)[0]
        va_idx = np.where(years == yr)[0]
        X_tr_mat, Y_tr_arr, X_va_mat, Y_va_arr = prepare_split(
            X_all, Y_all, tr_idx, va_idx, bio_cols, num_cols, binary_cols
        )
        inner_folds.append((yr, X_tr_mat, Y_tr_arr, X_va_mat, Y_va_arr, clusters_all[va_idx]))

    best_params, mean_train_bacc, y_true_oof, y_probs_oof, best_gamma, best_multipliers = (
        run_aligned_mlp_cv(inner_folds)
    )

    raw_bacc = balanced_accuracy_score(y_true_oof, np.argmax(y_probs_oof, axis=1))
    scaled_oof = np.power(np.clip(y_probs_oof, 1e-6, 1.0), best_gamma)
    y_pred_tuned = np.argmax(scaled_oof * best_multipliers, axis=1)
    tuned_bacc = balanced_accuracy_score(y_true_oof, y_pred_tuned)

    print("=" * 55)
    print(f"Elapsed Time                       : {time.time() - t0:.1f}s")
    print(f"Best Hyperparameters               : {best_params}")
    print(f"Mean Train BAcc                    : {mean_train_bacc:.4f}")
    print(f"BAcc Validacao sem calibracao      : {raw_bacc:.4f}")
    print(f"BAcc Validacao com calibracao      : {tuned_bacc:.4f}")
    print(f"Gamma aprendido                    : {best_gamma:.2f}")
    print(f"Multiplicadores aprendidos         : {np.round(best_multipliers, 3)}")
    print("=" * 55)

    print("\nMatriz de Confusao Validacao MLP Alinhado (Recall por classe):")
    labels = [0, 1, 2, 3]
    print(pd.DataFrame(
        confusion_matrix(y_true_oof, y_pred_tuned, labels=labels, normalize="true"),
        index=[f"Real_{i}" for i in labels],
        columns=[f"Prev_{i}" for i in labels],
    ).round(3), "\n")

    # Refit scalers and final MLP on 100% of available data (2013-2020)
    final_num_scaler = StandardScaler()
    X_full_num = final_num_scaler.fit_transform(X_all[num_cols])

    final_bio_scaler = StandardScaler()
    X_full_bio = np.nan_to_num(final_bio_scaler.fit_transform(X_all[bio_cols]), nan=0.0)

    X_full_mat = np.hstack([X_full_bio, X_full_num, X_all[binary_cols].values])
    final_model = MLPClassifier(**best_params, max_iter=1500, random_state=42)
    final_model.fit(X_full_mat, Y_all.values)

    artifact = {
        "mode": "mlp_aligned",
        "model": final_model,
        "num_scaler": final_num_scaler,
        "bio_scaler": final_bio_scaler,
        "bio_cols": bio_cols,
        "num_cols": num_cols,
        "binary_cols": binary_cols,
        "cols": bio_cols + num_cols + binary_cols,
        "prob_gamma": best_gamma,
        "class_multipliers": best_multipliers,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(artifact, f)

    PREPROCESSING_TAG = (
        f"Aligned MLP (clean features + no random ES + cluster CV) + gamma={best_gamma}"
    )
    log_experiment(
        model_type="MLPClassifier",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=tuned_bacc,
        best_params={
            "gamma": best_gamma,
            "multipliers": [round(float(x), 4) for x in best_multipliers],
            **best_params,
        },
    )


if __name__ == "__main__":
    main()
# python train_NN.py --data ../../data/classification_task2_train.csv --output ../best_model/model_NN.pkl