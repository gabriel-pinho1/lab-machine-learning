from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from aux import log_experiment, month_sine, read_table, trimester_sine
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FIXED_GAMMA = 1.0
MIN_THRESHOLD_GAP = 0.05


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Cyclical variables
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

    # Satellite availability flags
    df["CHL_valid"] = df["CHL_lag0"].notna().astype(float)
    df["PHYTO_valid"] = df["DIATO_lag0"].notna().astype(float)

    # Biological variables (excluding duplicated NANO and PICO columns with r = 1.0)
    bio_vars = ["CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO"]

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
    if "SST_lag0" in df.columns and "SST_lag15" in df.columns:
        new_features["SST_diff_15"] = df["SST_lag0"] - df["SST_lag15"]
    ui_cols_15 = [f"UI_lag{i}" for i in range(16) if f"UI_lag{i}" in df.columns]
    if ui_cols_15:
        new_features["UI_sum_15"] = df[ui_cols_15].sum(axis=1)
    ui_cols_30 = [f"UI_lag{i}" for i in range(31) if f"UI_lag{i}" in df.columns]
    if ui_cols_30:
        new_features["UI_sum_30"] = df[ui_cols_30].sum(axis=1)

    df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)

    # Keep only key weekly checkpoints for SST/UI and lag0 for biological variables
    keep_phys_lags = {0, 3, 7, 14, 21, 30}
    cols_to_drop = []
    for c in df.columns:
        if "_uncertainty" in c:
            cols_to_drop.append(c)
        elif c.startswith(("NANO_", "PICO_")):
            cols_to_drop.append(c)
        elif "_lag" in c:
            lag_num = int(c.split("_lag")[1])
            if c.startswith(("SST_", "UI_")):
                if lag_num not in keep_phys_lags:
                    cols_to_drop.append(c)
            elif lag_num > 0:
                cols_to_drop.append(c)

    meta_cols = ["Date", "PN", "Year", "Month", "Day", "YDOY", "Season", "spatial_cluster"]
    all_drop = set(cols_to_drop + meta_cols)
    return df.drop(columns=[c for c in all_drop if c in df.columns])


def get_feature_groups(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    binary_cols = [
        c for c in X.columns if c.startswith(("cluster_", "season_")) or c.endswith("_valid")
    ]
    num_cols = [c for c in X.columns if c not in binary_cols]
    return num_cols, binary_cols


def prepare_split(
    X: pd.DataFrame,
    Y: pd.Series,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    num_cols: list[str],
    binary_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_tr, Y_tr = X.iloc[train_idx], Y.iloc[train_idx]
    X_va, Y_va = X.iloc[val_idx], Y.iloc[val_idx]

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_tr_num = np.nan_to_num(
        scaler.fit_transform(imputer.fit_transform(X_tr[num_cols])),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    X_va_num = np.nan_to_num(
        scaler.transform(imputer.transform(X_va[num_cols])),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    X_tr_bin = np.nan_to_num(X_tr[binary_cols].to_numpy(dtype=float), nan=0.0)
    X_va_bin = np.nan_to_num(X_va[binary_cols].to_numpy(dtype=float), nan=0.0)

    X_tr_mat = np.hstack([X_tr_num, X_tr_bin])
    X_va_mat = np.hstack([X_va_num, X_va_bin])
    return X_tr_mat, Y_tr.to_numpy(), X_va_mat, Y_va.to_numpy()


def _expected_ordinal_scores(y_probs: np.ndarray, gamma: float = FIXED_GAMMA) -> np.ndarray:
    scaled = np.power(np.clip(y_probs, 1e-6, 1.0), gamma)
    norm_probs = scaled / np.sum(scaled, axis=1, keepdims=True)
    return norm_probs @ np.array([0.0, 1.0, 2.0, 3.0])


def predict_ordinal(
    y_probs: np.ndarray, thresholds: np.ndarray, gamma: float = FIXED_GAMMA
) -> np.ndarray:
    scores = _expected_ordinal_scores(y_probs, gamma=gamma)
    return np.digitize(scores, thresholds)

ACC_BONUS = 0.20  # try 0.10, 0.20, 0.30


def _search_best_thresholds(
    y_true: np.ndarray,
    scores_s: np.ndarray,
    candidate_grid: np.ndarray,
    min_gap: float = MIN_THRESHOLD_GAP,
    acc_bonus: float = ACC_BONUS,
    batch_size: int = 512,
) -> np.ndarray:
    M = len(candidate_grid)
    if M < 3:
        return np.array([0.5, 1.5, 2.5])

    counts = np.bincount(y_true, minlength=4)
    n_present = max(1, int((counts > 0).sum()))
    class_weights = np.where(counts > 0, 1.0 / (n_present * np.maximum(counts, 1)), 0.0)
    sample_weights = class_weights[y_true]

    B = (scores_s[:, None] >= candidate_grid[None, :]).astype(np.int8)

    triples_list = [
        (i, j, k)
        for i in range(M)
        for j in range(i + 1, M)
        if candidate_grid[j] - candidate_grid[i] >= min_gap
        for k in range(j + 1, M)
        if candidate_grid[k] - candidate_grid[j] >= min_gap
    ]
    if not triples_list:
        triples_list = [
            (i, j, k)
            for i in range(M)
            for j in range(i + 1, M)
            for k in range(j + 1, M)
        ]
    triples = np.array(triples_list, dtype=np.int32)

    best_score = -np.inf
    best_t = np.array([candidate_grid[0], candidate_grid[M // 2], candidate_grid[-1]])

    for start in range(0, len(triples), batch_size):
        batch = triples[start : start + batch_size]
        preds = B[:, batch[:, 0]] + B[:, batch[:, 1]] + B[:, batch[:, 2]]
        correct = preds == y_true[:, None]
        bacc_scores = sample_weights @ correct
        acc_scores = np.mean(correct, axis=0)
        obj_scores = bacc_scores + acc_bonus * acc_scores

        idx = int(np.argmax(obj_scores))
        if obj_scores[idx] > best_score:
            best_score = float(obj_scores[idx])
            best_t = candidate_grid[batch[idx]]

    return best_t
def tune_ordinal_thresholds_grid(
    y_true: np.ndarray, y_probs: np.ndarray, gamma: float = FIXED_GAMMA
) -> np.ndarray:
    scores_s = _expected_ordinal_scores(y_probs, gamma=gamma)

    # Stage 1: Coarse search combining data quantiles and uniform points in [0.05, 2.95]
    q_grid = np.quantile(scores_s, np.linspace(0.02, 0.98, 40))
    u_grid = np.linspace(0.05, 2.95, 20)
    coarse_grid = np.unique(np.round(np.concatenate([q_grid, u_grid]), 6))
    best_t = _search_best_thresholds(y_true, scores_s, coarse_grid)

    # Stage 2: Fine search (+/- 0.20 around each coarse threshold)
    fine_points = np.concatenate([
        np.linspace(max(0.01, best_t[0] - 0.20), min(2.98, best_t[0] + 0.20), 17),
        np.linspace(max(0.02, best_t[1] - 0.20), min(2.98, best_t[1] + 0.20), 17),
        np.linspace(max(0.03, best_t[2] - 0.20), min(2.99, best_t[2] + 0.20), 17),
    ])
    fine_grid = np.unique(np.round(fine_points, 6))
    return _search_best_thresholds(y_true, scores_s, fine_grid)


def fit_svm(
    params: dict,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    random_state: int = 42,
) -> SVC:
    clf = SVC(
        **params,
        probability=True,
        cache_size=500,
        random_state=random_state,
    )
    clf.fit(X_tr, Y_tr)
    return clf


def _evaluate_params_svm(
    params: dict,
    prepared_folds: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    random_state: int = 42,
):
    oof_true, oof_probs = [], []

    for _, X_tr, Y_tr, X_va, Y_va in prepared_folds:
        clf = fit_svm(params, X_tr, Y_tr, random_state=random_state)
        oof_true.append(Y_va)
        oof_probs.append(clf.predict_proba(X_va))

    y_true_oof = np.concatenate(oof_true)
    y_probs_oof = np.concatenate(oof_probs, axis=0)

    thresholds = tune_ordinal_thresholds_grid(y_true_oof, y_probs_oof, gamma=FIXED_GAMMA)
    y_pred_oof = predict_ordinal(y_probs_oof, thresholds, gamma=FIXED_GAMMA)
    tuned_oof_bacc = balanced_accuracy_score(y_true_oof, y_pred_oof)

    return params, float(tuned_oof_bacc), thresholds


def tune_hyperparameters_svm(
    prepared_folds: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    param_grid: list[dict],
    random_state: int = 42,
    n_jobs: int = -1,
):
    results = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_params_svm)(params, prepared_folds, random_state=random_state)
        for params in param_grid
    )
    return max(results, key=lambda r: r[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    Y_all = df["PN"]
    clusters_all = df["spatial_cluster"].values
    years = df["Date"].dt.year.values
    X_all = engineer_features(df)
    num_cols, binary_cols = get_feature_groups(X_all)

    PREPROCESSING_TAG = (
        f"single global SVC + bio lag0 & rolling7_15_30 + weekly phys lags (0,3,7,14,21,30) + "
        f"median impute + StandardScaler + ordinal E[y] thresholds "
        f"(gamma={FIXED_GAMMA}, min_gap={MIN_THRESHOLD_GAP}) + nested CV"
    )

    param_grid = list(
        ParameterGrid([
            {
                "kernel": ["rbf"],
                "C": [0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
                "gamma": ["scale", 1e-3, 5e-3, 1e-2, 5e-2, 1e-1],
                "class_weight": [None, ],
            },
            {
                "kernel": ["linear"],
                "C": [0.001, 0.01, 0.1, 1.0, 10.0],
                "class_weight": [None, ],
            },
        ])
    )

    val_years = [2013, 2016, 2018, 2019, 2020]
    test_years = [2016, 2018, 2019]
    random_state = 42

    outer_results = []
    all_test_true = []
    all_test_pred_tuned = []
    all_test_clusters = []

    for test_yr in test_years:
        inner_val_years = [yr for yr in val_years if yr != test_yr]
        if not inner_val_years:
            raise ValueError(f"No validation years remaining when holding out test year {test_yr}.")

        prepared_folds = [
            (
                yr,
                *prepare_split(
                    X_all,
                    Y_all,
                    np.where((years != test_yr) & (years != yr))[0],
                    np.where(years == yr)[0],
                    num_cols,
                    binary_cols,
                ),
            )
            for yr in inner_val_years
        ]

        best_params, inner_val_bacc, best_thresholds = tune_hyperparameters_svm(
            prepared_folds, param_grid, random_state=random_state
        )

        # Outer evaluation on held-out test_yr
        test_mask = years == test_yr
        X_tr_test, Y_tr_test, X_te, Y_te = prepare_split(
            X_all,
            Y_all,
            np.where(~test_mask)[0],
            np.where(test_mask)[0],
            num_cols,
            binary_cols,
        )

        outer_model = fit_svm(best_params, X_tr_test, Y_tr_test, random_state=random_state)
        probs_test = outer_model.predict_proba(X_te)

        y_te_pred_raw = np.argmax(probs_test, axis=1)
        y_te_pred_tuned = predict_ordinal(probs_test, best_thresholds, gamma=FIXED_GAMMA)

        raw_test_bacc = balanced_accuracy_score(Y_te, y_te_pred_raw)
        tuned_test_bacc = balanced_accuracy_score(Y_te, y_te_pred_tuned)

        all_test_true.append(Y_te)
        all_test_pred_tuned.append(y_te_pred_tuned)
        all_test_clusters.append(clusters_all[test_mask])

        outer_results.append({
            "test_year": test_yr,
            "n_samples": len(Y_te),
            "inner_val_bacc": inner_val_bacc,
            "raw_test_bacc": raw_test_bacc,
            "tuned_test_bacc": tuned_test_bacc,
            "best_params": best_params,
            "thresholds": best_thresholds,
        })

        print(
            f"Test Year {test_yr} (n={len(Y_te)}) | "
            f"Raw Test BAcc: {raw_test_bacc:.4f} | "
            f"Tuned Test BAcc: {tuned_test_bacc:.4f} | "
            f"Thresholds: {np.round(best_thresholds, 3)} | "
            f"Params: {best_params}"
        )

    total_test_samples = sum(r["n_samples"] for r in outer_results)
    nested_raw_test_bacc = sum(
        (r["n_samples"] / total_test_samples) * r["raw_test_bacc"] for r in outer_results
    )
    nested_tuned_test_bacc = sum(
        (r["n_samples"] / total_test_samples) * r["tuned_test_bacc"] for r in outer_results
    )

    best_fold = max(outer_results, key=lambda r: r["inner_val_bacc"])
    final_params = best_fold["best_params"]
    final_thresholds = best_fold["thresholds"]

    y_true_test_all = np.concatenate(all_test_true)
    y_pred_test_all = np.concatenate(all_test_pred_tuned)
    clusters_test_all = np.concatenate(all_test_clusters)
    labels = [0, 1, 2, 3]

    print("\n=== Nested Test Summary (Single Global SVC + Weekly Lags + Ordinal E[y]) ===")
    print(f"Weighted Raw Test BAcc   : {nested_raw_test_bacc:.4f}")
    print(f"Weighted Tuned Test BAcc : {nested_tuned_test_bacc:.4f}")
    print(f"Final Hyperparameters    : {final_params}")
    print(f"Fixed Gamma              : {FIXED_GAMMA:.2f}")
    print(f"Min Threshold Gap        : {MIN_THRESHOLD_GAP:.2f}")
    print(f"Final Ordinal Thresholds : {np.round(final_thresholds, 3)}")

    print("\n--- Overall Test Confusion Matrix (Tuned Recall / Row-Normalized) ---")
    print(
        pd.DataFrame(
            confusion_matrix(
                y_true_test_all, y_pred_test_all, labels=labels, normalize="true"
            ),
            index=[f"True_{i}" for i in labels],
            columns=[f"Pred_{i}" for i in labels],
        ).round(3),
        "\n",
    )

    for cluster_id in sorted(np.unique(clusters_test_all)):
        c_mask = clusters_test_all == cluster_id
        y_true_c = y_true_test_all[c_mask]
        y_pred_c = y_pred_test_all[c_mask]
        c_bacc = balanced_accuracy_score(y_true_c, y_pred_c)

        print(
            f"--- Diagnostic Breakdown (Single Global SVC) - Cluster {cluster_id} "
            f"(n={c_mask.sum()}, Tuned BAcc={c_bacc:.4f}) ---"
        )
        print(
            pd.DataFrame(
                confusion_matrix(
                    y_true_c, y_pred_c, labels=labels, normalize="true"
                ),
                index=[f"True_{i}" for i in labels],
                columns=[f"Pred_{i}" for i in labels],
            ).round(3),
            "\n",
        )

    # Final training on 100% of data
    final_imputer = SimpleImputer(strategy="median")
    final_scaler = StandardScaler()

    X_full_num = np.nan_to_num(
        final_scaler.fit_transform(final_imputer.fit_transform(X_all[num_cols])),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    X_full_bin = np.nan_to_num(X_all[binary_cols].to_numpy(dtype=float), nan=0.0)
    X_full_mat = np.hstack([X_full_num, X_full_bin])

    final_model = fit_svm(final_params, X_full_mat, Y_all.to_numpy(), random_state=random_state)

    model_artifact = {
        "model": final_model,
        "imputer": final_imputer,
        "scaler": final_scaler,
        "cols": num_cols + binary_cols,
        "num_cols": num_cols,
        "binary_cols": binary_cols,
        "prob_gamma": FIXED_GAMMA,
        "ordinal_thresholds": final_thresholds,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)

    log_experiment(
        model_type="SVC",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=nested_tuned_test_bacc,
        best_params={
            "random_state": random_state,
            "prob_gamma": FIXED_GAMMA,
            "min_threshold_gap": MIN_THRESHOLD_GAP,
            "ordinal_thresholds": [round(float(x), 4) for x in final_thresholds],
            **final_params,
        },
    )


if __name__ == "__main__":
    main()
    # python train_SVM.py --data ../../data/classification_task2_train.csv --output ../best_model/model_SVM.pkl

