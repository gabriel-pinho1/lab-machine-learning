"""Training script for Task 2: Extra-Trees classifier for Pseudo-nitzschia (PN).

Workflow
--------
1. Load the released dataset and sort it explicitly by Date.
2. Build the feature matrix (physical features by default; optional bio toggle).
3. Run Nested K-Fold CV following the fold-size weighted CV formula:
  - Outer loop (Test): representative years [2016, 2018, 2019], strictly held out.
  - Inner loop (Validation): remaining years from [2013, 2016, 2018, 2019, 2020],
     evaluated in parallel with `joblib.Parallel`.
4. Compare Raw (argmax) vs. Tuned (log-spaced class multipliers `w`) on each
   held-out test year, reporting Weighted Test BAcc, Macro F1, and confusion matrices
   (overall and by spatial cluster).
5. Run the exact same selection + fitting procedure on 100% of the data and
   save the final estimator and plain numerical state to `model.pkl`.

    
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid


N_CLASSES = 4
RANDOM_STATE = 42
N_ESTIMATORS = 500             # Number of trees used in CV and final fit
N_JOBS = -1                    # Parallel workers for hyperparameter search and final fits
USE_BIO = False                # False = physical/calendar/spatial only; True = add bio rollings
USE_CLASS_MULTIPLIERS = False  # Whether to save tuned multipliers `w` in the final model
MIN_RECALL_CLASS_0 = 0.40      # Guardrail to prevent Class 0 collapse when tuning `w`

# Logarithmic multiplier grid in [0.5, 4.0]
MULTIPLIER_MIN = 0.5
MULTIPLIER_MAX = 4.0
MULTIPLIER_GRID_POINTS = 10

# Representative years strictly held out for outer test evaluation chosen due to its normal behaviour
TEST_YEARS = [2016, 2018, 2019]

# Multi-class years used for inner validation 
VAL_YEARS = [2013, 2016, 2018, 2019, 2020]

# Meteorological seasons (Northern Hemisphere) for seasonal median imputation
SEASON_NAMES = ("winter", "spring", "summer", "autumn")

# Parameter grid for the Extra Trees model
PARAM_GRID = {
    "class_weight": ["balanced", None],
    "criterion": ["gini", "log_loss"],
    "min_samples_leaf": [15, 20, 25, 30, 35],
    "max_features": ["sqrt", 0.4],
    "max_depth": [None, 8],
}

# Data loading and feature engineering
def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def get_seasons(dates: pd.Series) -> np.ndarray:
    # Derive meteorological season (Northern Hemisphere) directly from Date
    months = dates.dt.month
    return np.array([
        SEASON_NAMES[(int(m) % 12) // 3] if pd.notna(m) else "unknown"
        for m in months
    ])


def engineer_features(df: pd.DataFrame, use_bio: bool = False) -> pd.DataFrame:
    df = df.copy()

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2.0 * np.pi * doy / 365.25)

    # Spatial cluster one-hot encoding
    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    new_features: dict[str, pd.Series] = {}

    # Physical trend/accumulation summaries
    if "SST_lag0" in df.columns and "SST_lag7" in df.columns:
        new_features["SST_diff_7"] = df["SST_lag0"] - df["SST_lag7"]
    ui_cols_15 = [f"UI_lag{i}" for i in range(16) if f"UI_lag{i}" in df.columns]
    if ui_cols_15:
        new_features["UI_sum_15"] = df[ui_cols_15].sum(axis=1)

    # Satellite biological features, excluding NANO/PICO since they show high correlation with other variables already used
    if use_bio:
        new_features["CHL_valid"] = df["CHL_lag0"].notna().astype(float)
        new_features["PHYTO_valid"] = df["DIATO_lag0"].notna().astype(float)

        bio_vars = ["CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO"]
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
        new_features["CHL_x_DIATO"] = new_features["CHL_mean7"] * new_features["DIATO_mean7"]

    if new_features:
        df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)

    # Drop uncertainties, duplicates, sparse bio lags > 0, and the target variable
    bio_prefixes = ("CHL_", "DIATO_", "DINO_", "HAPTO_", "GREEN_", "PROKAR_", "PROCHLO_", "MICRO_")
    cols_to_drop = []
    for c in df.columns:
        if "_uncertainty" in c or c.startswith(("NANO_", "PICO_")):
            cols_to_drop.append(c)
        elif not use_bio and c.startswith(bio_prefixes):
            cols_to_drop.append(c)
        elif "_lag" in c:
            lag_num = int(c.split("_lag")[1])
            if not c.startswith(("SST_", "UI_")) and lag_num > 0:
                cols_to_drop.append(c)

    meta_cols = ["Date", "PN", "Year", "Month", "Day", "Season", "spatial_cluster"]
    all_drop = set(cols_to_drop + meta_cols)
    return df.drop(columns=[c for c in all_drop if c in df.columns])


# Explicit median imputation since ExtraTrees does not accept NaNs natively

def fit_medians(X_train: pd.DataFrame, seasons_train: np.ndarray) -> dict:
    # Compute seasonal and global column medians strictly on the training split
    global_med = X_train.median(axis=0).fillna(0.0)
    by_season = {}
    for s in np.unique(seasons_train):
        if s == "unknown":
            continue
        s_mask = seasons_train == s
        # Fallback to global median if a column is completely NaN in this season
        by_season[str(s)] = (
            X_train.loc[s_mask].median(axis=0).fillna(global_med).to_dict()
        )
    return {
        "global": global_med.to_dict(),
        "by_season": by_season,
    }


def apply_medians(X: pd.DataFrame, seasons: np.ndarray, medians: dict) -> np.ndarray:
    # Fill missing values using seasonal training medians (fallback: global -> 0.0) and return a float NumPy array
    X_imp = X.astype(float)
    global_med = pd.Series(medians["global"], dtype=float).reindex(X_imp.columns).fillna(0.0)

    for s in np.unique(seasons):
        s_mask = seasons == s
        raw_season = medians["by_season"].get(str(s), {})
        fill_vals = pd.Series(raw_season, dtype=float).reindex(X_imp.columns).fillna(global_med)
        X_imp.loc[s_mask] = X_imp.loc[s_mask].fillna(fill_vals)

    return X_imp.fillna(global_med).to_numpy(dtype=float)


# Model, metrics and log-spaced multiplier tuning
def make_model(params: dict, n_jobs: int = 1) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
        **params,
    )

def predict_proba_aligned(clf: ExtraTreesClassifier, X_arr: np.ndarray) -> np.ndarray:
    # Returns an (N, 4) probability matrix aligned to class labels [0, 1, 2, 3]
    raw = clf.predict_proba(X_arr)
    aligned = np.zeros((len(X_arr), N_CLASSES), dtype=float)
    for idx, cls_label in enumerate(clf.classes_):
        aligned[:, int(cls_label)] = raw[:, idx]
    return aligned


def apply_multipliers(probs: np.ndarray, w: np.ndarray) -> np.ndarray:
    # Predict class labels using probability multipliers: argmax_c (w_c * p_c)
    return np.argmax(probs * w[None, :], axis=1)


def weighted_cv_bacc(y_folds: list[np.ndarray], pred_folds: list[np.ndarray]) -> float:
    # Weighted average of fold Balanced Accuracy by fold size m_k according to the theoretical slides
    total_n = sum(len(y_k) for y_k in y_folds)
    return float(
        sum(
            (len(y_k) / total_n) * balanced_accuracy_score(y_k, p_k)
            for y_k, p_k in zip(y_folds, pred_folds)
        )
    )


def tune_class_multipliers(
    y_folds: list[np.ndarray],
    probs_folds: list[np.ndarray],
    min_recall_0: float = MIN_RECALL_CLASS_0,
) -> tuple[np.ndarray, float]:
    # Grid-search log-spaced multipliers w = [1.0, w1, w2, w3] on inner folds.

    # Uses exact per-sample weights equivalent to the fold-size weighted CV BAcc
    #formula so all combinations run much gfaster without always calling scikit
    log_grid = np.geomspace(MULTIPLIER_MIN, MULTIPLIER_MAX, MULTIPLIER_GRID_POINTS)
    if not np.any(np.isclose(log_grid, 1.0)):
        log_grid = np.sort(np.append(log_grid, 1.0))

    # Precompute exact per-sample weights matching weighted_cv_bacc(y_folds, pred_folds)
    total_n = sum(len(y_k) for y_k in y_folds)
    sw_list = []
    for y_k in y_folds:
        counts = np.bincount(y_k, minlength=N_CLASSES)
        n_present = max(1, int((counts > 0).sum()))
        fold_w = len(y_k) / total_n
        cls_w = np.where(counts > 0, fold_w / (n_present * np.maximum(counts, 1)), 0.0)
        sw_list.append(cls_w[y_k])

    y_all = np.concatenate(y_folds)
    probs_all = np.concatenate(probs_folds, axis=0)
    sw_all = np.concatenate(sw_list)

    mask_0 = y_all == 0
    has_0 = np.any(mask_0)

    best_score = -1.0
    best_w = np.ones(N_CLASSES, dtype=float)

    for w1 in log_grid:
        for w2 in log_grid:
            for w3 in log_grid:
                w = np.array([1.0, w1, w2, w3], dtype=float)
                preds = np.argmax(probs_all * w[None, :], axis=1)

                # Guardrail: prevent sacrificing Class 0 recall completely
                if has_0 and np.mean(preds[mask_0] == 0) < min_recall_0:
                    continue

                score = float(sw_all @ (preds == y_all))
                if score > best_score:
                    best_score = score
                    best_w = w

    return best_w, best_score



# Parallel inner CV evaluation

def _evaluate_config(
    params: dict,
    precomputed_splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict:
    # Evaluate one hyperparameter config across all inner folds
    y_folds, probs_folds, pred_folds = [], [], []

    for X_tr, y_tr, X_va, y_va in precomputed_splits:
        # Use n_jobs=1 inside parallel workers to avoid CPU oversubscription
        clf = make_model(params, n_jobs=1).fit(X_tr, y_tr)
        probs_va = predict_proba_aligned(clf, X_va)

        y_folds.append(y_va)
        probs_folds.append(probs_va)
        pred_folds.append(np.argmax(probs_va, axis=1))

    raw_bacc = weighted_cv_bacc(y_folds, pred_folds)
    best_w, tuned_bacc = tune_class_multipliers(y_folds, probs_folds)

    return {
        "params": params,
        "raw_bacc": raw_bacc,
        "tuned_bacc": tuned_bacc,
        "w": best_w,
    }


def select_and_fit(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    years_dev: np.ndarray,
    seasons_dev: np.ndarray,
    inner_val_years: list[int],
    configs: list[dict],
) -> dict:
    # Select best Raw and Tuned configs via parallel inner K-fold CV, then refit on X_dev
    # Precompute imputed arrays once per inner fold (strictly fit medians on inner train)
    precomputed_splits = []
    for val_yr in inner_val_years:
        val_mask = years_dev == val_yr
        tr_mask = ~val_mask
        medians = fit_medians(X_dev.iloc[tr_mask], seasons_dev[tr_mask])
        X_tr = apply_medians(X_dev.iloc[tr_mask], seasons_dev[tr_mask], medians)
        X_va = apply_medians(X_dev.iloc[val_mask], seasons_dev[val_mask], medians)
        precomputed_splits.append((X_tr, y_dev[tr_mask], X_va, y_dev[val_mask]))

    # Parallel evaluation across hyperparameter configurations
    cv_results = Parallel(n_jobs=N_JOBS)(
        delayed(_evaluate_config)(params, precomputed_splits) for params in configs
    )

    best_raw = max(cv_results, key=lambda r: r["raw_bacc"])
    best_tuned = max(cv_results, key=lambda r: r["tuned_bacc"])

    # Refit winning model(s) on 100% of X_dev using all available cores
    dev_medians = fit_medians(X_dev, seasons_dev)
    X_dev_imp = apply_medians(X_dev, seasons_dev, dev_medians)

    raw_model = make_model(best_raw["params"], n_jobs=N_JOBS).fit(X_dev_imp, y_dev)
    #if best_tuned["params"] == best_raw["params"]:
    tuned_model = raw_model
    #else:
    #    tuned_model = make_model(best_tuned["params"], n_jobs=N_JOBS).fit(X_dev_imp, y_dev)

    return {
        "medians": dev_medians,
        "raw_model": raw_model,
        "raw_params": best_raw["params"],
        "raw_inner_bacc": best_raw["raw_bacc"],
        "tuned_model": tuned_model,
        "tuned_params": best_tuned["params"],
        "tuned_inner_bacc": best_tuned["tuned_bacc"],
        "tuned_w": best_tuned["w"],
    }



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path, help="Training table (.csv or .xlsx)")
    parser.add_argument("--output", required=True, type=Path, help="Output path for model.pkl")
    args = parser.parse_args()

    # Load and sort chronologically 
    df = load_table(args.data).sort_values("Date").reset_index(drop=True)
    y_all = df["PN"].to_numpy(dtype=int)
    years_all = df["Date"].dt.year.to_numpy()
    seasons_all = get_seasons(df["Date"])
    clusters_all = df["spatial_cluster"].to_numpy()

    # Build feature matrix
    X_all = engineer_features(df, use_bio=USE_BIO)
    configs = list(ParameterGrid(PARAM_GRID))
    print(f"Rows: {len(df)} | Features: {X_all.shape[1]} (USE_BIO={USE_BIO})")
    print(f"Class counts [0..3]: {np.bincount(y_all, minlength=N_CLASSES)}")
    print(f"Grid size: {len(configs)} configs | Parallel n_jobs={N_JOBS}")
    print(f"Outer Test Years: {TEST_YEARS} | Inner Val Years: {VAL_YEARS}\n")

    # Outer Nested K-Fold CV as on the slides
    outer_y_true: list[np.ndarray] = []
    outer_pred_raw: list[np.ndarray] = []
    outer_pred_tuned: list[np.ndarray] = []
    outer_clusters: list[np.ndarray] = []
    fold_rows = []

    for test_yr in TEST_YEARS:
        test_mask = years_all == test_yr
        dev_mask = ~test_mask
        inner_val_years = [yr for yr in VAL_YEARS if yr != test_yr]

        # Entire selection + tuning happens strictly on dev_mask (test_yr never seen)
        fitted = select_and_fit(
            X_all.iloc[dev_mask],
            y_all[dev_mask],
            years_all[dev_mask],
            seasons_all[dev_mask],
            inner_val_years,
            configs,
        )

        # Evaluate both Raw and Tuned strategies on the isolated outer test year
        X_test = apply_medians(X_all.iloc[test_mask], seasons_all[test_mask], fitted["medians"])
        probs_raw_test = predict_proba_aligned(fitted["raw_model"], X_test)
        probs_tuned_test = predict_proba_aligned(fitted["tuned_model"], X_test)

        y_te = y_all[test_mask]
        pred_raw = np.argmax(probs_raw_test, axis=1)
        pred_tuned = apply_multipliers(probs_tuned_test, fitted["tuned_w"])

        raw_bacc = balanced_accuracy_score(y_te, pred_raw)
        tuned_bacc = balanced_accuracy_score(y_te, pred_tuned)
        raw_f1 = f1_score(y_te, pred_raw, average="macro", zero_division=0)
        tuned_f1 = f1_score(y_te, pred_tuned, average="macro", zero_division=0)

        outer_y_true.append(y_te)
        outer_pred_raw.append(pred_raw)
        outer_pred_tuned.append(pred_tuned)
        outer_clusters.append(clusters_all[test_mask])

        fold_rows.append({
            "test_year": test_yr,
            "n_samples": len(y_te),
            "raw_val_BAcc": fitted["raw_inner_bacc"],
            "raw_test_BAcc": raw_bacc,
            "tuned_val_BAcc": fitted["tuned_inner_bacc"],
            "tuned_test_BAcc": tuned_bacc,
            "raw_F1": raw_f1,
            "tuned_F1": tuned_f1,
            "multipliers": np.round(fitted["tuned_w"], 2).tolist(),
        })

    # Aggregate outer test metrics (weighted by fold size m_k as in the slide)
    weighted_raw_bacc = weighted_cv_bacc(outer_y_true, outer_pred_raw)
    weighted_tuned_bacc = weighted_cv_bacc(outer_y_true, outer_pred_tuned)

    y_test_all = np.concatenate(outer_y_true)
    pred_raw_all = np.concatenate(outer_pred_raw)
    pred_tuned_all = np.concatenate(outer_pred_tuned)
    clusters_test_all = np.concatenate(outer_clusters)

    overall_raw_f1 = f1_score(y_test_all, pred_raw_all, average="macro", zero_division=0)
    overall_tuned_f1 = f1_score(y_test_all, pred_tuned_all, average="macro", zero_division=0)

    print("=== Per-Year Outer Test Results ===")
    print(pd.DataFrame(fold_rows).round(4).to_string(index=False))

    print("\n=== Nested Test Summary (Weighted by Fold Size m_k) ===")
    print(f"Weighted Raw Test BAcc   : {weighted_raw_bacc:.4f} | Overall Raw Macro F1   : {overall_raw_f1:.4f}")
    print(f"Weighted Tuned Test BAcc : {weighted_tuned_bacc:.4f} | Overall Tuned Macro F1 : {overall_tuned_f1:.4f}")
    print(f"Multipliers gain (BAcc)  : {weighted_tuned_bacc - weighted_raw_bacc:+.4f}")

    # Inspect confusion matrices for the active decision rule
    active_preds = pred_tuned_all if USE_CLASS_MULTIPLIERS else pred_raw_all
    rule_label = "Tuned Multipliers" if USE_CLASS_MULTIPLIERS else "Raw Argmax"
    labels = [0, 1, 2, 3]

    print(f"\n--- Overall Test Confusion Matrix ({rule_label}, Row-Normalized Recall) ---")
    print(
        pd.DataFrame(
            confusion_matrix(y_test_all, active_preds, labels=labels, normalize="true"),
            index=[f"True_{i}" for i in labels],
            columns=[f"Pred_{i}" for i in labels],
        ).round(3)
    )

    print(f"\n--- Diagnostic Breakdown by Spatial Cluster ({rule_label}) ---")
    for cluster_id in sorted(np.unique(clusters_test_all)):
        c_mask = clusters_test_all == cluster_id
        y_c = y_test_all[c_mask]
        p_c = active_preds[c_mask]
        c_bacc = balanced_accuracy_score(y_c, p_c)
        c_f1 = f1_score(y_c, p_c, average="macro", zero_division=0)

        print(f"\nCluster {cluster_id} (n={c_mask.sum()}, BAcc={c_bacc:.4f}, Macro F1={c_f1:.4f})")
        print(
            pd.DataFrame(
                confusion_matrix(y_c, p_c, labels=labels, normalize="true"),
                index=[f"True_{i}" for i in labels],
                columns=[f"Pred_{i}" for i in labels],
            ).round(3)
        )

    # Final fit on 100% of the data using the exact same train procedure
    final_fit = select_and_fit(X_all, y_all, years_all, seasons_all, VAL_YEARS, configs)

    if USE_CLASS_MULTIPLIERS:
        final_model = final_fit["tuned_model"]
        final_params = final_fit["tuned_params"]
        final_w = final_fit["tuned_w"]
        final_cv_bacc = final_fit["tuned_inner_bacc"]
    else:
        final_model = final_fit["raw_model"]
        final_params = final_fit["raw_params"]
        final_w = np.ones(N_CLASSES, dtype=float)
        final_cv_bacc = final_fit["raw_inner_bacc"]

    print("\n=== Final Production Model (100% of Data) ===")
    print(f"Active Mode           : {rule_label}")
    print(f"Weighted Raw Test BAcc   : {weighted_raw_bacc:.4f}")
    print(f"Selected Params       : {final_params}")
    print(f"Saved Multipliers w   : {np.round(final_w, 3)}")

    # Save only the fitted estimator and plain numerical state 
    artifact = {
        "model": final_model,
        "feature_columns": list(X_all.columns),
        "medians": final_fit["medians"],
        "use_bio": USE_BIO,
        "class_multipliers": final_w,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(artifact, f)
    print(f"Saved model artifact to {args.output}")


if __name__ == "__main__":
    main()
# python train_extratrees.py --data ../../data/classification_task2_train.csv --output ../best_model/model_extratrees.pkl