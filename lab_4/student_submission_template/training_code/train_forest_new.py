from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import warnings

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

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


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
    # Bug fix: verificava f"{var}_lag{i}" (sobra "MICRO") em vez de "DIATO"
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


def fit_frank_hall(
    X: pd.DataFrame,
    y: np.ndarray,
    n_estimators: int = 400,
    random_state: int = 42,
    n_jobs: int = 1,
    **rf_params,
) -> list[RandomForestClassifier]:
    """Treina 3 Random Forests binarios (y>=1, y>=2, y>=3) e devolve lista simples."""
    models: list[RandomForestClassifier] = []
    for k in (1, 2, 3):
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            criterion="gini",
            random_state=random_state + k,
            n_jobs=n_jobs,
            **rf_params,
        )
        clf.fit(X, (y >= k).astype(int))
        models.append(clf)
    return models


def predict_proba_cumulative(
    models: list[RandomForestClassifier], X: pd.DataFrame
) -> np.ndarray:
    """Devolve matriz (N, 3) com [P(y>=1), P(y>=2), P(y>=3)]."""
    cum_probs = np.zeros((len(X), 3), dtype=float)
    for idx, clf in enumerate(models):
        probs = clf.predict_proba(X)
        if 1 in clf.classes_:
            pos_col = int(np.where(clf.classes_ == 1)[0][0])
            cum_probs[:, idx] = probs[:, pos_col]
    return cum_probs


def cum_to_multiclass_probs(cum_probs: np.ndarray) -> np.ndarray:
    """Reconstroi probabilidades das 4 classes (usado para raw argmax e log_loss)."""
    p_ge1 = cum_probs[:, 0]
    p_ge2 = np.minimum(cum_probs[:, 1], p_ge1)
    p_ge3 = np.minimum(cum_probs[:, 2], p_ge2)

    p0 = np.clip(1.0 - p_ge1, 0.0, 1.0)
    p1 = np.clip(p_ge1 - p_ge2, 0.0, 1.0)
    p2 = np.clip(p_ge2 - p_ge3, 0.0, 1.0)
    p3 = np.clip(p_ge3, 0.0, 1.0)

    probs = np.column_stack([p0, p1, p2, p3])
    row_sums = probs.sum(axis=1, keepdims=True)
    return np.divide(probs, np.where(row_sums > 0, row_sums, 1.0))


def predict_cascade(cum_probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Regra em cascata sobre [P(>=1), P(>=2), P(>=3)]."""
    t1, t2, t3 = thresholds
    preds = np.zeros(len(cum_probs), dtype=int)
    preds[cum_probs[:, 0] >= t1] = 1
    preds[cum_probs[:, 1] >= t2] = 2
    preds[cum_probs[:, 2] >= t3] = 3
    return preds


def tune_cascade_thresholds(
    y_true: np.ndarray, cum_probs: np.ndarray, min_recall_0: float = 0.40
) -> tuple[np.ndarray, bool]:
    """Otimiza (t1, t2, t3) no OOF pooled com guardrail de recall minimo na classe 0."""
    t_grid = np.linspace(0.10, 0.70, 13)
    mask_0 = y_true == 0
    has_0 = np.any(mask_0)

    best_score = -1.0
    best_t = np.array([0.35, 0.35, 0.35])
    found_valid = False

    for t1 in t_grid:
        c1 = cum_probs[:, 0] >= t1
        for t2 in t_grid:
            if t1 > t2:
                continue
            c2 = cum_probs[:, 1] >= t2
            for t3 in t_grid:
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
                    found_valid = True

    return best_t, found_valid


def bacc_excluding_class1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """BAcc apenas nas classes {0, 2, 3} (remove a oscilacao da Classe 1 rara)."""
    mask = y_true != 1
    if not np.any(mask):
        return float("nan")
    return float(balanced_accuracy_score(y_true[mask], y_pred[mask]))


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
        models = fit_frank_hall(
            X_all.iloc[train_idx],
            Y_all.iloc[train_idx].values,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=1,
            **params,
        )
        oof_true.append(Y_all.iloc[val_idx].values)
        oof_cum.append(predict_proba_cumulative(models, X_all.iloc[val_idx]))

    y_true_oof = np.concatenate(oof_true)
    cum_oof = np.concatenate(oof_cum, axis=0)

    thresholds, found_valid = tune_cascade_thresholds(y_true_oof, cum_oof, min_recall_0=0.40)
    y_pred_oof = predict_cascade(cum_oof, thresholds)
    tuned_oof_bacc = balanced_accuracy_score(y_true_oof, y_pred_oof)

    return params, float(tuned_oof_bacc), thresholds, found_valid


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
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    Y_all = df["PN"]
    clusters_all = df["spatial_cluster"].values
    years = df["Date"].dt.year.values
    X_all = engineer_features(df)

    PREPROCESSING_TAG = (
        "Frank&Hall 3-binary RF (gini) + cascade thresholds + reduced FE (YDOY only) + "
        "pooled inner CV (2020 included)"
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
        inner_splits = [
            (
                yr,
                np.where((years != test_yr) & (years != yr))[0],
                np.where(years == yr)[0],
            )
            for yr in inner_val_years
        ]

        best_params, inner_val_bacc, best_thresholds, valid_t = tune_hyperparameters_fh(
            X_all, Y_all, inner_splits, param_grid
        )

        test_mask = years == test_yr
        outer_models = fit_frank_hall(
            X_all.iloc[~test_mask],
            Y_all.iloc[~test_mask].values,
            n_estimators=FINAL_N_ESTIMATORS,
            n_jobs=-1,
            random_state=random_state,
            **best_params,
        )

        cum_test = predict_proba_cumulative(outer_models, X_all.iloc[test_mask])
        probs_test = cum_to_multiclass_probs(cum_test)

        y_te_true = Y_all.iloc[test_mask].values
        y_te_pred_raw = np.argmax(probs_test, axis=1)
        y_te_pred_tuned = predict_cascade(cum_test, best_thresholds)

        c1_true = int(np.sum(y_te_true == 1))
        c1_hits = int(np.sum((y_te_true == 1) & (y_te_pred_tuned == 1)))
        c1_preds = int(np.sum(y_te_pred_tuned == 1))

        all_test_true.append(y_te_true)
        all_test_pred_tuned.append(y_te_pred_tuned)
        all_test_probs.append(probs_test)
        all_test_clusters.append(clusters_all[test_mask])

        outer_results.append({
            "test_year": test_yr,
            "n_samples": len(y_te_true),
            "inner_val_bacc": inner_val_bacc,
            "raw_test_bacc": balanced_accuracy_score(y_te_true, y_te_pred_raw),
            "tuned_test_bacc": balanced_accuracy_score(y_te_true, y_te_pred_tuned),
            "tuned_bacc_023": bacc_excluding_class1(y_te_true, y_te_pred_tuned),
            "tuned_F1": f1_score(y_te_true, y_te_pred_tuned, average="macro", zero_division=0),
            "C1_hits": f"{c1_hits}/{c1_true}",
            "Pred_1": c1_preds,
            "thresholds": np.round(best_thresholds, 2).tolist(),
            "valid_t": valid_t,
            "best_params": best_params,
        })

    # Tabela limpa por ano de teste (para testar se o 0.4234 veio de um unico ano)
    print("=== Per-Year Outer Test Results (Frank & Hall RF - Pooled Inner CV) ===")
    summary_df = pd.DataFrame(outer_results).drop(columns=["best_params"]).round(4)
    print(summary_df.to_string(index=False))
    for r in outer_results:
        print(f"  Params {r['test_year']}: {r['best_params']}")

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
    pooled_bacc_023 = bacc_excluding_class1(y_true_test_all, y_pred_test_all)
    qwk = cohen_kappa_score(y_true_test_all, y_pred_test_all, weights="quadratic")
    mae = mean_absolute_error(y_true_test_all, y_pred_test_all)
    ll = log_loss(y_true_test_all, probs_test_all, labels=labels)

    print("\n=== Nested Test Summary (Frank & Hall RF + Cascade Thresholds) ===")
    print(f"n_estimators                : {FINAL_N_ESTIMATORS}")
    print(f"Weighted Raw Test BAcc      : {nested_raw_test_bacc:.4f}")
    print(f"Weighted Tuned Test BAcc    : {nested_tuned_test_bacc:.4f}")
    print(f"Pooled BAcc {{0,2,3}}         : {pooled_bacc_023:.4f} (excl. rare Class 1)")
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
        c_bacc_023 = bacc_excluding_class1(y_true_c, y_pred_c)

        print(
            f"--- Diagnostic Breakdown (Cascade RF) - Cluster {cluster_id} "
            f"(n={c_mask.sum()}, Tuned BAcc={c_bacc:.4f}, BAcc{{0,2,3}}={c_bacc_023:.4f}) ---"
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

    # Treino final em 100% dos dados guardando apenas lista simples de 3 RFs do sklearn
    final_models = fit_frank_hall(
        X_all,
        Y_all.values,
        n_estimators=FINAL_N_ESTIMATORS,
        n_jobs=-1,
        random_state=random_state,
        **final_params,
    )

    model_artifact = {
        "models": final_models,
        "feature_columns": list(X_all.columns),
        "thresholds": final_thresholds.tolist(),
        "criterion": "gini",
        "min_recall_0": 0.40,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)
    print(f"Saved model artifact to {args.output}")

    log_experiment(
        model_type="FrankHallOrdinalRF",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=nested_tuned_test_bacc,
        best_params={
            "n_estimators": FINAL_N_ESTIMATORS,
            "random_state": random_state,
            "thresholds": [round(float(x), 4) for x in final_thresholds],
            **final_params,
        },
    )


if __name__ == "__main__":
    main()
    # python train_forest_new.py --data ../../data/classification_task2_train.csv --output ../best_model/model_forest_new.pkl