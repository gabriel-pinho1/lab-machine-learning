'''from __future__ import annotations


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


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = month_sine(df)
    df = trimester_sine(df)

    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df[f"season_{s}"] = (df["Season"] == s).astype(float)

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["YDOY_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # Satellite availability flags
    df["CHL_valid"] = df["CHL_lag0"].notna().astype(float)
    df["PHYTO_valid"] = df["DIATO_lag0"].notna().astype(float)

    # Biological variables (excluding NANO and PICO duplicates with r = 1.0)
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
    phyto_cols_30 = [f"DIATO_lag{i}" for i in range(31) if f"{var}_lag{i}" in df.columns]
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

    # Drop uncertainties, duplicated NANO/PICO columns, and sparse biological lags > 0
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
    triples = np.array(
        [(i, j, k) for i in range(M) for j in range(i + 1, M) for k in range(j + 1, M)],
        dtype=np.int32,
    )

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
        f"single global RF + bio lag0 & rolling7_15_30 + interactions + "
        f"ordinal E[y] thresholds (gamma={FIXED_GAMMA}) + nested CV"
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

    print("\n=== Nested Test Summary (Single Global RF + Ordinal E[y] Thresholds) ===")
    print(f"Diminishing Returns Tree Cutoff: {diminished_returns}")
    print(f"Weighted Raw Test BAcc         : {nested_raw_test_bacc:.4f}")
    print(f"Weighted Tuned Test BAcc       : {nested_tuned_test_bacc:.4f}")
    print(f"Final Hyperparameters          : {final_params}")
    print(f"Fixed Gamma                    : {FIXED_GAMMA:.2f}")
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
            "ordinal_thresholds": [round(float(x), 4) for x in final_thresholds],
            **final_params,
        },
    )


if __name__ == "__main__":
    main()
# python train_forest.py --data ../../data/classification_task2_train.csv --output ../best_model/model_forest.pkl'''


from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from aux import log_experiment, read_table
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
)
from sklearn.model_selection import ParameterGrid


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Codificacao temporal ciclica continua (sem redundancia month/trimester/season)
    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["YDOY_cos"] = np.cos(2 * np.pi * doy / 365.25)

    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    # Satellite availability flags
    df["CHL_valid"] = df["CHL_lag0"].notna().astype(float)
    df["PHYTO_valid"] = df["DIATO_lag0"].notna().astype(float)

    # Biological variables (excluding NANO and PICO duplicates with r = 1.0)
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
    ui_cols_15 = [f"UI_lag{i}" for i in range(16) if f"UI_lag{i}" in df.columns]
    if ui_cols_15:
        new_features["UI_sum_15"] = df[ui_cols_15].sum(axis=1)

    df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)

    # Drop uncertainties, duplicated NANO/PICO columns, and sparse biological lags > 0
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
    return df.drop(columns=[c for c in all_drop if c in df.columns])


class FrankHallOrdinalRF:
    """Decomposicao Ordinal de Frank & Hall com 3 Random Forests binarios."""

    def __init__(self, n_estimators: int = 400, random_state: int = 42, n_jobs: int = 1, **rf_params):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.rf_params = rf_params
        self.models: list[RandomForestClassifier] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> FrankHallOrdinalRF:
        self.models = []
        # k = 1: P(y >= 1) | k = 2: P(y >= 2) | k = 3: P(y >= 3)
        for k in (1, 2, 3):
            y_bin = (y >= k).astype(int)
            clf = RandomForestClassifier(
                n_estimators=self.n_estimators,
                criterion="gini",
                random_state=self.random_state + k,
                n_jobs=self.n_jobs,
                **self.rf_params,
            )
            clf.fit(X, y_bin)
            self.models.append(clf)
        return self

    def predict_proba_cumulative(self, X: pd.DataFrame) -> np.ndarray:
        """Devolve matriz (N, 3) com [P(y>=1), P(y>=2), P(y>=3)]."""
        cum_probs = np.zeros((len(X), 3), dtype=float)
        for idx, clf in enumerate(self.models):
            probs = clf.predict_proba(X)
            if 1 in clf.classes_:
                pos_col = int(np.where(clf.classes_ == 1)[0][0])
                cum_probs[:, idx] = probs[:, pos_col]
        return cum_probs

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Reconstroi probabilidades das 4 classes (usado para log_loss)."""
        cum = self.predict_proba_cumulative(X)
        p_ge1 = cum[:, 0]
        p_ge2 = np.minimum(cum[:, 1], p_ge1)
        p_ge3 = np.minimum(cum[:, 2], p_ge2)

        p0 = np.clip(1.0 - p_ge1, 0.0, 1.0)
        p1 = np.clip(p_ge1 - p_ge2, 0.0, 1.0)
        p2 = np.clip(p_ge2 - p_ge3, 0.0, 1.0)
        p3 = np.clip(p_ge3, 0.0, 1.0)

        probs = np.column_stack([p0, p1, p2, p3])
        row_sums = probs.sum(axis=1, keepdims=True)
        return np.divide(probs, np.where(row_sums > 0, row_sums, 1.0))


def predict_cascade(cum_probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """
    Regra ordinal em cascata sobre probabilidades cumulativas [P(>=1), P(>=2), P(>=3)]:
      - se P(>=3) >= t3 -> 3
      - senao se P(>=2) >= t2 -> 2
      - senao se P(>=1) >= t1 -> 1
      - senao -> 0
    """
    t1, t2, t3 = thresholds
    preds = np.zeros(len(cum_probs), dtype=int)
    preds[cum_probs[:, 0] >= t1] = 1
    preds[cum_probs[:, 1] >= t2] = 2
    preds[cum_probs[:, 2] >= t3] = 3
    return preds


def tune_cascade_thresholds(
    y_true: np.ndarray, cum_probs: np.ndarray, min_recall_0: float = 0.40
) -> np.ndarray:
    """Otimiza (t1, t2, t3) por grid search com guardrail de recall minimo na classe 0."""
    t1_grid = np.linspace(0.10, 0.70, 13)
    t2_grid = np.linspace(0.10, 0.70, 13)
    t3_grid = np.linspace(0.10, 0.70, 13)

    mask_0 = y_true == 0
    has_0 = np.any(mask_0)

    best_score = -1.0
    best_t = np.array([0.35, 0.35, 0.35])

    for t1 in t1_grid:
        c1 = cum_probs[:, 0] >= t1
        for t2 in t2_grid:
            if t1 > t2:  # evita entrar no loop de t3 desnecessariamente
                continue
            c2 = cum_probs[:, 1] >= t2
            for t3 in t3_grid:
                if t2 > t3:
                    continue
                c3 = cum_probs[:, 2] >= t3
                preds = np.zeros(len(y_true), dtype=int)
                preds[c1] = 1
                preds[c2] = 2
                preds[c3] = 3

                if has_0 and np.mean(preds[mask_0] == 0) < min_recall_0:
                    continue

                score = balanced_accuracy_score(y_true, preds)
                if score > best_score:
                    best_score = score
                    best_t = np.array([t1, t2, t3])

    return best_t


def _evaluate_params_fh(
    params: dict,
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    inner_splits: list[tuple[int, np.ndarray, np.ndarray]],
    n_estimators: int = 250,
    random_state: int = 42,
):
    oof_true, oof_cum = [], []

    for _, train_idx, val_idx in inner_splits:
        model = FrankHallOrdinalRF(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=1,
            **params,
        )
        model.fit(X_all.iloc[train_idx], Y_all.iloc[train_idx].values)
        oof_true.append(Y_all.iloc[val_idx].values)
        oof_cum.append(model.predict_proba_cumulative(X_all.iloc[val_idx]))

    y_true_oof = np.concatenate(oof_true)
    cum_oof = np.concatenate(oof_cum, axis=0)

    thresholds = tune_cascade_thresholds(y_true_oof, cum_oof, min_recall_0=0.40)
    y_pred_oof = predict_cascade(cum_oof, thresholds)
    tuned_oof_bacc = balanced_accuracy_score(y_true_oof, y_pred_oof)

    return params, float(tuned_oof_bacc), thresholds


def tune_hyperparameters_fh(
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    inner_splits: list[tuple[int, np.ndarray, np.ndarray]],
    param_grid: list[dict],
    n_jobs: int = -1,
):
    results = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_params_fh)(params, X_all, Y_all, inner_splits)
        for params in param_grid
    )
    return max(results, key=lambda r: r[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    df = df.sort_values("Date").reset_index(drop=True)

    Y_all = df["PN"]
    clusters_all = df["spatial_cluster"].values
    years = df["Date"].dt.year.values
    X_all = engineer_features(df)

    PREPROCESSING_TAG = (
        "Frank&Hall 3-binary RF + cascade thresholds + reduced FE (YDOY only) + "
        "2020 in inner CV"
    )

    param_grid = list(
        ParameterGrid({
            "class_weight": [None, "balanced_subsample"],
            "max_depth": [4, 6, 10, 14],
            "min_samples_split": [4, 8],
            "min_samples_leaf": [3, 5, 10],
            "max_features": ["sqrt", 0.5],
        })
    )

    # 2020 incluido no inner CV para que os thresholds vejam todos os exemplos da classe 1
    val_years = [2013, 2016, 2018, 2019, 2020]
    test_years = [2016, 2018, 2019]
    random_state = 42
    FINAL_N_ESTIMATORS = 400

    outer_results = []
    all_test_true = []
    all_test_pred_tuned = []
    all_test_probs = []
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

        best_params, inner_val_bacc, best_thresholds = tune_hyperparameters_fh(
            X_all, Y_all, inner_splits, param_grid
        )

        test_mask = years == test_yr
        outer_model = FrankHallOrdinalRF(
            n_estimators=FINAL_N_ESTIMATORS,
            n_jobs=-1,
            random_state=random_state,
            **best_params,
        )
        outer_model.fit(X_all.iloc[~test_mask], Y_all.iloc[~test_mask].values)

        cum_test = outer_model.predict_proba_cumulative(X_all.iloc[test_mask])
        probs_test = outer_model.predict_proba(X_all.iloc[test_mask])

        y_te_true = Y_all.iloc[test_mask].values
        y_te_pred_raw = np.argmax(probs_test, axis=1)
        y_te_pred_tuned = predict_cascade(cum_test, best_thresholds)

        raw_test_bacc = balanced_accuracy_score(y_te_true, y_te_pred_raw)
        tuned_test_bacc = balanced_accuracy_score(y_te_true, y_te_pred_tuned)

        all_test_true.append(y_te_true)
        all_test_pred_tuned.append(y_te_pred_tuned)
        all_test_probs.append(probs_test)
        all_test_clusters.append(clusters_all[test_mask])

        outer_results.append({
            "test_year": test_yr,
            "n_samples": len(y_te_true),
            "inner_val_bacc": inner_val_bacc,
            "raw_test_bacc": raw_test_bacc,
            "tuned_test_bacc": tuned_test_bacc,
            "best_params": best_params,
            "thresholds": best_thresholds,
        })

        print(
            f"Test Year {test_yr} (n={len(y_te_true)}) | "
            f"Raw Test BAcc: {raw_test_bacc:.4f} | "
            f"Tuned Test BAcc: {tuned_test_bacc:.4f} | "
            f"Thresholds (t1,t2,t3): {np.round(best_thresholds, 3)} | "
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
    final_thresholds = np.median(
        np.vstack([r["thresholds"] for r in outer_results]), axis=0
    )

    y_true_test_all = np.concatenate(all_test_true)
    y_pred_test_all = np.concatenate(all_test_pred_tuned)
    probs_test_all = np.concatenate(all_test_probs, axis=0)
    clusters_test_all = np.concatenate(all_test_clusters)
    labels = [0, 1, 2, 3]

    macro_f1 = f1_score(y_true_test_all, y_pred_test_all, average="macro", zero_division=0)
    qwk = cohen_kappa_score(y_true_test_all, y_pred_test_all, weights="quadratic")
    mae = mean_absolute_error(y_true_test_all, y_pred_test_all)
    ll = log_loss(y_true_test_all, probs_test_all, labels=labels)

    print("\n=== Nested Test Summary (Frank & Hall RF + Cascade Thresholds) ===")
    print(f"n_estimators                : {FINAL_N_ESTIMATORS}")
    print(f"Weighted Raw Test BAcc      : {nested_raw_test_bacc:.4f}")
    print(f"Weighted Tuned Test BAcc    : {nested_tuned_test_bacc:.4f}")
    print(f"Overall Macro F1            : {macro_f1:.4f}")
    print(f"Overall QWK (ordinal)       : {qwk:.4f}")
    print(f"Overall MAE (classes)       : {mae:.4f}")
    print(f"Overall Log Loss (raw probs): {ll:.4f}")
    print(f"Final Hyperparameters       : {final_params}")
    print(f"Final Median Thresholds     : {np.round(final_thresholds, 3)}")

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
            f"--- Diagnostic Breakdown (Cascade RF) - Cluster {cluster_id} "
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

    # Treino final em 100% dos dados com Frank & Hall
    final_model = FrankHallOrdinalRF(
        n_estimators=FINAL_N_ESTIMATORS,
        n_jobs=-1,
        random_state=random_state,
        **final_params,
    )
    final_model.fit(X_all, Y_all.values)

    model_artifact = {
        "model": final_model,
        "cols": list(X_all.columns),
        "cascade_thresholds": final_thresholds,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)

    log_experiment(
        model_type="FrankHallOrdinalRF_Cascade",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=nested_tuned_test_bacc,
        best_params={
            "n_estimators": FINAL_N_ESTIMATORS,
            "random_state": random_state,
            "cascade_thresholds": [round(float(x), 4) for x in final_thresholds],
            **final_params,
        },
    )


if __name__ == "__main__":
    main()

# python train_forest.py --data ../../data/classification_task2_train.csv --output ../best_model/model_forest.pkl