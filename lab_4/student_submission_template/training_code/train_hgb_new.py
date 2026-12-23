"""Training script for Task 2: Regularized HistGradientBoosting for Pseudo-nitzschia (PN).

Mirrors `train_extratrees.py` (identical nested CV splits, fold-size weighted BAcc,
and log-spaced multipliers) while adding boosting-specific regularization:
- Feature subsampling per split (`max_features` in [0.2, 0.4, 0.7]) to break
  collinearity across SST/UI lags.
- Shallow trees (`max_depth` in [2, 3]) + stronger L2 (`[2.0, 10.0, 40.0]`) +
  moderate `min_samples_leaf` (`[10, 20, 35]`) so minority blooms are not starved.
- Validation-driven iteration selection via `staged_predict_proba` across inner
  CV folds (checkpoints 20..200 by 10), selecting `best_iter` with a smooth
  fold-weighted balanced log-loss (or direct BAcc) without leaking outer test years.

"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import pickle
from pathlib import Path
import warnings

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    def threadpool_limits(limits: int = 1):  # type: ignore[misc]
        return nullcontext()

# Suppress benign sklearn warning when folds/clusters have 0 samples of Class 1
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

# --------------------------------------------------------------------------- #
# Configuration (aligned with train_extratrees.py)
# --------------------------------------------------------------------------- #
N_CLASSES = 4
RANDOM_STATE = 42
LEARNING_RATE = 0.03           # Fixed smooth learning rate; best_iter is tuned via staged_predict_proba
MAX_ITER = 200                 # Upper bound for boosting iterations
ITER_STEP = 10                 # Evaluate inner CV every 10 trees (20, 30, ..., 200)
MIN_ITER = 10
PATIENCE = 3
ITER_CHECKPOINTS = list(range(MIN_ITER, MAX_ITER + 1, ITER_STEP))

# Criterion to choose `best_iter` along the boosting path of each config:
# - "balanced_log_loss": smooth, fold- & class-weighted log-loss (avoids 1-sample BAcc spikes)
# - "bacc": direct fold-weighted CV BAcc at each checkpoint
STOPPING_METRIC = "balanced_log_loss"

N_JOBS = -1
USE_BIO = False                # Physical features outperformed bio features on both ET and HGB
USE_CLASS_MULTIPLIERS = False  # Whether to save tuned multipliers `w` in the final artifact
MIN_RECALL_CLASS_0 = 0.40      # Guardrail when tuning `w`

# Logarithmic multiplier grid in [0.5, 4.0]
MULTIPLIER_MIN = 0.5
MULTIPLIER_MAX = 4.0
MULTIPLIER_GRID_POINTS = 10

# Representative ("normal") years strictly held out for outer test evaluation
TEST_YEARS = [2016, 2018, 2019]

# Multi-class years used for inner validation (2020 included here, never in outer test)
VAL_YEARS = [2013, 2016, 2018, 2019, 2020]

# Smart regularized grid (108 configs: 3 points on continuous/scale levers to detect interior optima)
PARAM_GRID = {
    "weight_power": [0.5],        # 0.5 = sqrt-balanced (~4.3x C1), 1.0 = full balanced (~18.5x C1)
    "max_depth": [2, 3],
    "min_samples_leaf": [10, 20, 35],
    "l2_regularization": [5.0, 15.0, 35.0],
    "max_features": [0.2, 0.4, 0.7],
}


# --------------------------------------------------------------------------- #
# Data loading & feature engineering (identical to train_extratrees.py)
# --------------------------------------------------------------------------- #
def load_table(path: Path) -> pd.DataFrame:
    """Load CSV or Excel file and parse the Date column."""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Replace dense SST/UI daily lags (92 cols) with 23 physical summaries (31 total features)."""
    out: dict[str, pd.Series | np.ndarray] = {}

    doy = df["Date"].dt.dayofyear
    out["YDOY_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["YDOY_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    for c in range(6):
        out[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    sst = lambda a, b: [f"SST_lag{i}" for i in range(a, b + 1) if f"SST_lag{i}" in df.columns]
    ui = lambda a, b: [f"UI_lag{i}" for i in range(a, b + 1) if f"UI_lag{i}" in df.columns]

    windows = [(1, 3), (4, 7), (8, 15), (16, 30), (31, 45)]

    # --- SST: disjoint window means + trends + volatility ---
    out["SST_lag0"] = df["SST_lag0"]
    for a, b in windows:
        out[f"SST_mean_{a}_{b}"] = df[sst(a, b)].mean(axis=1)

    sst_m1_7 = df[sst(1, 7)].mean(axis=1)
    sst_m1_15 = df[sst(1, 15)].mean(axis=1)
    out["SST_diff_0_7"] = out["SST_lag0"] - out["SST_mean_4_7"]
    out["SST_diff_7_30"] = sst_m1_7 - out["SST_mean_16_30"]
    out["SST_diff_15_45"] = sst_m1_15 - out["SST_mean_31_45"]
    out["SST_std_15"] = df[sst(0, 15)].std(axis=1)
    out["SST_std_45"] = df[sst(0, 45)].std(axis=1)

    # --- UI: disjoint window means + relaxation shifts + persistence/extremes ---
    out["UI_lag0"] = df["UI_lag0"]
    for a, b in windows:
        out[f"UI_mean_{a}_{b}"] = df[ui(a, b)].mean(axis=1)

    ui_m1_7 = df[ui(1, 7)].mean(axis=1)
    ui_m1_15 = df[ui(1, 15)].mean(axis=1)
    out["UI_relax_7_15"] = ui_m1_7 - out["UI_mean_8_15"]
    out["UI_relax_15_30"] = ui_m1_15 - out["UI_mean_16_30"]

    ui_0_15 = df[ui(0, 15)]
    ui_0_30 = df[ui(0, 30)]
    # Missing-safe fraction of upwelling-favorable days (UI > 0)
    out["UI_pos_frac_15"] = ui_0_15.gt(0).where(ui_0_15.notna()).mean(axis=1)
    out["UI_pos_frac_30"] = ui_0_30.gt(0).where(ui_0_30.notna()).mean(axis=1)
    out["UI_max_15"] = ui_0_15.max(axis=1)
    out["UI_min_15"] = ui_0_15.min(axis=1)

    return pd.DataFrame(out, index=df.index)


# --------------------------------------------------------------------------- #
# Model, metrics & log-spaced multiplier tuning
# --------------------------------------------------------------------------- #
def compute_train_sample_weights(y_train: np.ndarray, power: float) -> np.ndarray | None:
    """Compute tempered class weights strictly on y_train.

    weight_c = (N / (K * N_c)) ** power
      - power = 0.0 -> None (uniform weights)
      - power = 0.5 -> sqrt-balanced (curbs Class 1 over-prediction)
      - power = 1.0 -> exact equivalent to class_weight='balanced'

    Passed via `sample_weight` instead of dict `class_weight` to avoid a
    scikit-learn HGB ValueError if a class is absent in any split.
    """
    if power == 0.0:
        return None
    classes, counts = np.unique(y_train, return_counts=True)
    n_total = len(y_train)
    k = len(classes)
    cls_w = {int(c): float((n_total / (k * cnt)) ** power) for c, cnt in zip(classes, counts)}
    return np.array([cls_w[int(y)] for y in y_train], dtype=float)


def make_model(params: dict, max_iter: int = MAX_ITER) -> HistGradientBoostingClassifier:
    """Instantiate a regularized HistGradientBoosting classifier."""
    model_params = {k: v for k, v in params.items() if k != "weight_power"}
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=LEARNING_RATE,
        early_stopping=False,  # Handled explicitly via inner CV folds below
        random_state=RANDOM_STATE,
        **model_params,
    )


def align_probs(raw_probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Align raw predict_proba output to full (N, 4) matrix for labels [0, 1, 2, 3]."""
    aligned = np.zeros((len(raw_probs), N_CLASSES), dtype=float)
    aligned[:, classes.astype(int)] = raw_probs
    return aligned


def predict_proba_aligned(clf: HistGradientBoostingClassifier, X_arr: np.ndarray) -> np.ndarray:
    """Return an (N, 4) probability matrix aligned to class labels [0, 1, 2, 3]."""
    return align_probs(clf.predict_proba(X_arr), clf.classes_)


def apply_multipliers(probs: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Predict class labels using probability multipliers: argmax_c (w_c * p_c)."""
    return np.argmax(probs * w[None, :], axis=1)


def build_fold_sample_weights(y_folds: list[np.ndarray]) -> np.ndarray:
    """Compute exact per-sample weights matching fold-size weighted macro-recall (BAcc).

    Weights sum to 1.0: each fold k gets weight m_k / sum(m_j), split equally
    across the classes present in fold k and across samples of each class.
    """
    total_n = sum(len(y_k) for y_k in y_folds)
    sw_list = []
    for y_k in y_folds:
        counts = np.bincount(y_k, minlength=N_CLASSES)
        n_present = max(1, int((counts > 0).sum()))
        fold_w = len(y_k) / total_n
        cls_w = np.where(counts > 0, fold_w / (n_present * np.maximum(counts, 1)), 0.0)
        sw_list.append(cls_w[y_k])
    return np.concatenate(sw_list)


def weighted_cv_bacc(y_folds: list[np.ndarray], pred_folds: list[np.ndarray]) -> float:
    """Weighted average of fold Balanced Accuracy by fold size m_k."""
    total_n = sum(len(y_k) for y_k in y_folds)
    return float(
        sum(
            (len(y_k) / total_n) * balanced_accuracy_score(y_k, p_k)
            for y_k, p_k in zip(y_folds, pred_folds)
        )
    )


def tune_class_multipliers(
    y_all: np.ndarray,
    probs_all: np.ndarray,
    sw_all: np.ndarray,
    min_recall_0: float = MIN_RECALL_CLASS_0,
) -> tuple[np.ndarray, float]:
    """Grid-search log-spaced multipliers w = [1.0, w1, w2, w3] on inner OOF probabilities."""
    log_grid = np.geomspace(MULTIPLIER_MIN, MULTIPLIER_MAX, MULTIPLIER_GRID_POINTS)
    if not np.any(np.isclose(log_grid, 1.0)):
        log_grid = np.sort(np.append(log_grid, 1.0))

    mask_0 = y_all == 0
    has_0 = np.any(mask_0)

    best_score = -1.0
    best_w = np.ones(N_CLASSES, dtype=float)

    for w1 in log_grid:
        for w2 in log_grid:
            for w3 in log_grid:
                w = np.array([1.0, w1, w2, w3], dtype=float)
                preds = np.argmax(probs_all * w[None, :], axis=1)

                if has_0 and np.mean(preds[mask_0] == 0) < min_recall_0:
                    continue

                score = float(sw_all @ (preds == y_all))
                if score > best_score:
                    best_score = score
                    best_w = w

    return best_w, best_score


# --------------------------------------------------------------------------- #
# Parallel inner CV with validation-driven iteration selection + refit train(D)
# --------------------------------------------------------------------------- #
def _evaluate_config(
    params: dict,
    precomputed_splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict:
    """Evaluate one config across inner folds and pick best_iter with patience."""
    y_folds = [split[3] for split in precomputed_splits]
    y_all = np.concatenate(y_folds)
    sw_val = build_fold_sample_weights(y_folds)

    weight_power = params["weight_power"]
    checkpoint_set = set(ITER_CHECKPOINTS)
    probs_by_ckpt: dict[int, list[np.ndarray]] = {it: [] for it in ITER_CHECKPOINTS}

    # Cap internal OpenMP threads to 1 per worker to avoid CPU oversubscription
    with threadpool_limits(limits=1):
        for X_tr, y_tr, X_va, _ in precomputed_splits:
            sw_tr = compute_train_sample_weights(y_tr, weight_power)
            clf = make_model(params, max_iter=MAX_ITER).fit(X_tr, y_tr, sample_weight=sw_tr)
            classes = clf.classes_
            for step_idx, raw_p in enumerate(clf.staged_predict_proba(X_va), start=1):
                if step_idx in checkpoint_set:
                    probs_by_ckpt[step_idx].append(align_probs(raw_p, classes))

    # Select best_iter across checkpoints with early-stopping patience
    best_iter = ITER_CHECKPOINTS[0]
    best_stop_val = np.inf if STOPPING_METRIC == "balanced_log_loss" else -1.0
    best_probs_all = np.empty((len(y_all), N_CLASSES), dtype=float)
    no_improve = 0
    row_idx = np.arange(len(y_all))

    for it in ITER_CHECKPOINTS:
        probs_all = np.concatenate(probs_by_ckpt[it], axis=0)
        if STOPPING_METRIC == "balanced_log_loss":
            p_true = np.clip(probs_all[row_idx, y_all], 1e-15, 1.0)
            stop_val = float(-(sw_val @ np.log(p_true)))
            is_better = stop_val < best_stop_val - 1e-6
        else:
            stop_val = float(sw_val @ (np.argmax(probs_all, axis=1) == y_all))
            is_better = stop_val > best_stop_val + 1e-6

        if is_better:
            best_stop_val = stop_val
            best_iter = it
            best_probs_all = probs_all
            no_improve = 0
        else:
            no_improve += 1
            if PATIENCE is not None and no_improve >= PATIENCE:
                break

    raw_bacc = float(sw_val @ (np.argmax(best_probs_all, axis=1) == y_all))
    best_w, tuned_bacc = tune_class_multipliers(y_all, best_probs_all, sw_val)

    return {
        "params": params,
        "best_iter": best_iter,
        "raw_bacc": raw_bacc,
        "tuned_bacc": tuned_bacc,
        "w": best_w,
    }


def select_and_fit(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    years_dev: np.ndarray,
    inner_val_years: list[int],
    configs: list[dict],
) -> dict:
    """Select best Raw and Tuned configs (+ best_iter) via inner CV, then refit on X_dev."""
    precomputed_splits = []
    for val_yr in inner_val_years:
        val_mask = years_dev == val_yr
        tr_mask = ~val_mask
        precomputed_splits.append((X_dev[tr_mask], y_dev[tr_mask], X_dev[val_mask], y_dev[val_mask]))

    cv_results = Parallel(n_jobs=N_JOBS)(
        delayed(_evaluate_config)(params, precomputed_splits) for params in configs
    )

    best_raw = max(cv_results, key=lambda r: r["raw_bacc"])
    best_tuned = max(cv_results, key=lambda r: r["tuned_bacc"])

    sw_raw = compute_train_sample_weights(y_dev, best_raw["params"]["weight_power"])
    raw_model = make_model(best_raw["params"], max_iter=best_raw["best_iter"]).fit(
        X_dev, y_dev, sample_weight=sw_raw
    )
    if best_tuned["params"] == best_raw["params"] and best_tuned["best_iter"] == best_raw["best_iter"]:
        tuned_model = raw_model
    else:
        sw_tuned = compute_train_sample_weights(y_dev, best_tuned["params"]["weight_power"])
        tuned_model = make_model(best_tuned["params"], max_iter=best_tuned["best_iter"]).fit(
            X_dev, y_dev, sample_weight=sw_tuned
        )

    return {
        "raw_model": raw_model,
        "raw_params": {**best_raw["params"], "max_iter": best_raw["best_iter"]},
        "raw_inner_bacc": best_raw["raw_bacc"],
        "tuned_model": tuned_model,
        "tuned_params": {**best_tuned["params"], "max_iter": best_tuned["best_iter"]},
        "tuned_inner_bacc": best_tuned["tuned_bacc"],
        "tuned_w": best_tuned["w"],
    }


# --------------------------------------------------------------------------- #
# Main workflow
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path, help="Training table (.csv or .xlsx)")
    parser.add_argument("--output", required=True, type=Path, help="Output path for model.pkl")
    args = parser.parse_args()

    # 1) Load and sort chronologically (explicit date sorting)
    df = load_table(args.data).sort_values("Date").reset_index(drop=True)
    y_all = df["PN"].to_numpy(dtype=int)
    years_all = df["Date"].dt.year.to_numpy()
    clusters_all = df["spatial_cluster"].to_numpy()

    # 2) Build feature matrix
    X_df = engineer_features(df)
    X_all = X_df.to_numpy(dtype=float)
    configs = list(ParameterGrid(PARAM_GRID))

    print(f"Rows: {len(df)} | Features: {X_all.shape[1]} (USE_BIO={USE_BIO})")
    print(f"Class counts [0..3]: {np.bincount(y_all, minlength=N_CLASSES)}")
    print(f"Grid size: {len(configs)} configs | Checkpoints: {MIN_ITER}..{MAX_ITER} step {ITER_STEP} ({STOPPING_METRIC})")
    print(f"Outer Test Years: {TEST_YEARS} | Inner Val Years: {VAL_YEARS}\n")

    # 3) Outer Nested K-Fold CV (zero leakage between train/val and held-out test year)
    outer_y_true: list[np.ndarray] = []
    outer_pred_raw: list[np.ndarray] = []
    outer_pred_tuned: list[np.ndarray] = []
    outer_clusters: list[np.ndarray] = []
    fold_rows = []

    for test_yr in TEST_YEARS:
        test_mask = years_all == test_yr
        dev_mask = ~test_mask
        inner_val_years = [yr for yr in VAL_YEARS if yr != test_yr]

        fitted = select_and_fit(
            X_all[dev_mask],
            y_all[dev_mask],
            years_all[dev_mask],
            inner_val_years,
            configs,
        )

        probs_raw_test = predict_proba_aligned(fitted["raw_model"], X_all[test_mask])
        probs_tuned_test = predict_proba_aligned(fitted["tuned_model"], X_all[test_mask])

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
            "raw_iter": fitted["raw_params"]["max_iter"],
            "raw_val_BAcc": fitted["raw_inner_bacc"],
            "raw_test_BAcc": raw_bacc,
            "tuned_iter": fitted["tuned_params"]["max_iter"],
            "tuned_val_BAcc": fitted["tuned_inner_bacc"],
            "tuned_test_BAcc": tuned_bacc,
            "raw_F1": raw_f1,
            "tuned_F1": tuned_f1,
            "multipliers": np.round(fitted["tuned_w"], 2).tolist(),
        })

    # 4) Aggregate outer test metrics (weighted by fold size m_k)
    weighted_raw_bacc = weighted_cv_bacc(outer_y_true, outer_pred_raw)
    weighted_tuned_bacc = weighted_cv_bacc(outer_y_true, outer_pred_tuned)

    y_test_all = np.concatenate(outer_y_true)
    pred_raw_all = np.concatenate(outer_pred_raw)
    pred_tuned_all = np.concatenate(outer_pred_tuned)
    clusters_test_all = np.concatenate(outer_clusters)

    overall_raw_f1 = f1_score(y_test_all, pred_raw_all, average="macro", zero_division=0)
    overall_tuned_f1 = f1_score(y_test_all, pred_tuned_all, average="macro", zero_division=0)

    print("=== Per-Year Outer Test Results (Regularized HGB) ===")
    print(pd.DataFrame(fold_rows).round(4).to_string(index=False))

    print("\n=== Nested Test Summary (Weighted by Fold Size m_k) ===")
    print(f"Weighted Raw Test BAcc   : {weighted_raw_bacc:.4f} | Overall Raw Macro F1   : {overall_raw_f1:.4f}")
    print(f"Weighted Tuned Test BAcc : {weighted_tuned_bacc:.4f} | Overall Tuned Macro F1 : {overall_tuned_f1:.4f}")
    print(f"Multipliers gain (BAcc)  : {weighted_tuned_bacc - weighted_raw_bacc:+.4f}")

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

    # 5) Final fit on 100% of the data using the exact same train(T) procedure
    final_fit = select_and_fit(X_all, y_all, years_all, VAL_YEARS, configs)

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
    print(f"Full-CV Weighted BAcc : {final_cv_bacc:.4f}")
    print(f"Selected Params       : {final_params}")
    print(f"Saved Multipliers w   : {np.round(final_w, 3)}")

    artifact = {
        "model": final_model,
        "feature_columns": list(X_df.columns),
        "use_bio": USE_BIO,
        "class_multipliers": final_w,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(artifact, f)
    print(f"Saved model artifact to {args.output}")


if __name__ == "__main__":
    main()
# python train_hgb_new.py --data ../../data/classification_task2_train.csv --output ../best_model/model_hgb_new.pkl