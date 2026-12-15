from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from aux import log_experiment, month_sine, read_table, trimester_sine
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import ParameterGrid

FIXED_GAMMA = 0.75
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


def _predict_proba_aligned(clf: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    raw_probs = clf.predict_proba(X)
    aligned = np.zeros((len(X), 4), dtype=float)
    for idx, cls_label in enumerate(clf.classes_):
        aligned[:, int(cls_label)] = raw_probs[:, idx]
    return aligned


def _expected_ordinal_scores(y_probs: np.ndarray, gamma: float = FIXED_GAMMA) -> np.ndarray:
    scaled = np.power(np.clip(y_probs, 1e-6, 1.0), gamma)
    norm_probs = scaled / np.sum(scaled, axis=1, keepdims=True)
    return norm_probs @ np.array([0.0, 1.0, 2.0, 3.0])


def predict_ordinal(
    y_probs: np.ndarray, thresholds: np.ndarray, gamma: float = FIXED_GAMMA
) -> np.ndarray:
    scores = _expected_ordinal_scores(y_probs, gamma=gamma)
    return np.digitize(scores, thresholds)


def _search_best_thresholds(
    y_true: np.ndarray,
    scores_s: np.ndarray,
    candidate_grid: np.ndarray,
    min_gap: float = MIN_THRESHOLD_GAP,
    batch_size: int = 512,
) -> np.ndarray:
    M = len(candidate_grid)
    if M < 3:
        return np.array([0.5, 1.5, 2.5])

    counts = np.bincount(y_true, minlength=4)
    n_present = max(1, int((counts > 0).sum()))
    class_weights = np.where(counts > 0, 1.0 / (n_present * np.maximum(counts, 1)), 0.0)
    sample_weights = class_weights[y_true]

    # Matriz binaria (N, M): True se score_i >= threshold_m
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

    best_score = -1.0
    best_t = np.array([candidate_grid[0], candidate_grid[M // 2], candidate_grid[-1]])

    for start in range(0, len(triples), batch_size):
        batch = triples[start : start + batch_size]
        preds = B[:, batch[:, 0]] + B[:, batch[:, 1]] + B[:, batch[:, 2]]
        bacc_scores = sample_weights @ (preds == y_true[:, None])

        idx = int(np.argmax(bacc_scores))
        if bacc_scores[idx] > best_score:
            best_score = float(bacc_scores[idx])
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


def _evaluate_params_rf(
    params: dict,
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    inner_splits: list[tuple[int, np.ndarray, np.ndarray]],
    n_estimators: int = 200,
    random_state: int = 42,
):
    oof_true, oof_probs = [], []

    for _, train_idx, val_idx in inner_splits:
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            criterion="gini",
            random_state=random_state,
            n_jobs=1,
            **params,
        )
        clf.fit(X_all.iloc[train_idx], Y_all.iloc[train_idx].values)
        oof_true.append(Y_all.iloc[val_idx].values)
        oof_probs.append(_predict_proba_aligned(clf, X_all.iloc[val_idx]))

    y_true_oof = np.concatenate(oof_true)
    y_probs_oof = np.concatenate(oof_probs, axis=0)

    thresholds = tune_ordinal_thresholds_grid(y_true_oof, y_probs_oof, gamma=FIXED_GAMMA)
    y_pred_oof = predict_ordinal(y_probs_oof, thresholds, gamma=FIXED_GAMMA)
    tuned_oof_bacc = balanced_accuracy_score(y_true_oof, y_pred_oof)

    return params, float(tuned_oof_bacc), thresholds


def tune_hyperparameters_rf(
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    inner_splits: list[tuple[int, np.ndarray, np.ndarray]],
    param_grid: list[dict],
    n_jobs: int = -1,
):
    results = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_params_rf)(params, X_all, Y_all, inner_splits)
        for params in param_grid
    )
    return max(results, key=lambda r: r[1])


def find_diminishing_returns_trees(
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    inner_splits: list[tuple[int, np.ndarray, np.ndarray]],
    best_cfg: dict,
    random_state: int = 42,
) -> int:
    tree_steps = range(50, 701, 25)
    fold_curves = []

    for _, train_idx, val_idx in inner_splits:
        X_tr, X_va = X_all.iloc[train_idx], X_all.iloc[val_idx]
        Y_tr, Y_va = Y_all.iloc[train_idx], Y_all.iloc[val_idx]

        big_model = RandomForestClassifier(
            n_estimators=700,
            criterion="gini",
            n_jobs=-1,
            random_state=random_state,
            **best_cfg,
        )
        big_model.fit(X_tr, Y_tr.values)

        all_tree_probs = np.array(
            [tree.predict_proba(X_va.to_numpy()) for tree in big_model.estimators_]
        )
        fold_scores = [
            balanced_accuracy_score(
                Y_va, np.argmax(np.mean(all_tree_probs[:k], axis=0), axis=1)
            )
            for k in tree_steps
        ]
        fold_curves.append(fold_scores)

    mean_curve = np.mean(fold_curves, axis=0)
    bacc_700 = mean_curve[-1]
    window = 4
    threshold = 0.998 * bacc_700

    for i in range(len(tree_steps) - window + 1):
        if all(score >= threshold for score in mean_curve[i : i + window]):
            return int(tree_steps[i])
    return int(tree_steps[-1])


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

    PREPROCESSING_TAG = (
        f"single global RF + bio lag0 & rolling7_15_30 + weekly phys lags (0,3,7,14,21,30) + "
        f"ordinal E[y] thresholds (gamma={FIXED_GAMMA}, min_gap={MIN_THRESHOLD_GAP}) + nested CV"
    )

    param_grid = list(
        ParameterGrid({
            "class_weight": ["balanced", "balanced_subsample"],
            "max_depth": [6, 10, 15, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 3, 5],
            "max_features": ["sqrt", 0.5],
        })
    )

    val_years = [2013, 2016, 2018, 2019]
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

        inner_splits = [
            (
                yr,
                np.where((years != test_yr) & (years != yr))[0],
                np.where(years == yr)[0],
            )
            for yr in inner_val_years
        ]

        best_params, inner_val_bacc, best_thresholds = tune_hyperparameters_rf(
            X_all, Y_all, inner_splits, param_grid
        )

        # Avaliacao exterior no ano test_yr completamente isolado
        test_mask = years == test_yr
        outer_model = RandomForestClassifier(
            n_estimators=400,
            criterion="gini",
            n_jobs=-1,
            random_state=random_state,
            **best_params,
        )
        outer_model.fit(X_all.iloc[~test_mask], Y_all.iloc[~test_mask].values)

        probs_test = _predict_proba_aligned(outer_model, X_all.iloc[test_mask])

        y_te_true = Y_all.iloc[test_mask].values
        y_te_pred_raw = np.argmax(probs_test, axis=1)
        y_te_pred_tuned = predict_ordinal(probs_test, best_thresholds, gamma=FIXED_GAMMA)

        raw_test_bacc = balanced_accuracy_score(y_te_true, y_te_pred_raw)
        tuned_test_bacc = balanced_accuracy_score(y_te_true, y_te_pred_tuned)

        all_test_true.append(y_te_true)
        all_test_pred_tuned.append(y_te_pred_tuned)
        all_test_clusters.append(clusters_all[test_mask])

        outer_results.append({
            "test_year": test_yr,
            "n_samples": len(y_te_true),
            "inner_val_bacc": inner_val_bacc,
            "raw_test_bacc": raw_test_bacc,
            "tuned_test_bacc": tuned_test_bacc,
            "best_params": best_params,
            "thresholds": best_thresholds,
            "inner_splits": inner_splits,
        })

        print(
            f"Test Year {test_yr} (n={len(y_te_true)}) | "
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

    diminished_returns = find_diminishing_returns_trees(
        X_all, Y_all, best_fold["inner_splits"], final_params, random_state=random_state
    )

    y_true_test_all = np.concatenate(all_test_true)
    y_pred_test_all = np.concatenate(all_test_pred_tuned)
    clusters_test_all = np.concatenate(all_test_clusters)
    labels = [0, 1, 2, 3]

    print("\n=== Nested Test Summary (Single Global RF + Weekly Lags + Ordinal E[y]) ===")
    print(f"Diminishing Returns Tree Cutoff: {diminished_returns}")
    print(f"Weighted Raw Test BAcc         : {nested_raw_test_bacc:.4f}")
    print(f"Weighted Tuned Test BAcc       : {nested_tuned_test_bacc:.4f}")
    print(f"Final Hyperparameters          : {final_params}")
    print(f"Fixed Gamma                    : {FIXED_GAMMA:.2f}")
    print(f"Min Threshold Gap              : {MIN_THRESHOLD_GAP:.2f}")
    print(f"Final Ordinal Thresholds       : {np.round(final_thresholds, 3)}")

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
            f"--- Diagnostic Breakdown (Single Global RF) - Cluster {cluster_id} "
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

    # Treino final em 100% dos dados com um unico modelo global para todos os clusters
    final_model = RandomForestClassifier(
        n_estimators=diminished_returns,
        criterion="gini",
        n_jobs=-1,
        random_state=random_state,
        **final_params,
    )
    final_model.fit(X_all, Y_all.values)

    model_artifact = {
        "model": final_model,
        "cols": list(X_all.columns),
        "prob_gamma": FIXED_GAMMA,
        "ordinal_thresholds": final_thresholds,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)

    log_experiment(
        model_type="RandomForestClassifier",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=nested_tuned_test_bacc,
        best_params={
            "n_estimators": diminished_returns,
            "random_state": random_state,
            "prob_gamma": FIXED_GAMMA,
            "min_threshold_gap": MIN_THRESHOLD_GAP,
            "ordinal_thresholds": [round(float(x), 4) for x in final_thresholds],
            **final_params,
        },
    )


if __name__ == "__main__":
    main()
# python train_forest.py --data ../../data/classification_task2_train.csv --output ../best_model/model_forest.pkl