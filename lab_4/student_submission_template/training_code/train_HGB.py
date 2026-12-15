from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import time

from aux import log_experiment, missing_value_count, month_sine, read_table, trimester_sine
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


class OrdinalHGBClassifier:
    """
    Classificador Ordinal Acumulado (Frank & Hall) sobre HistGradientBoostingClassifier.
    Treina 3 cabeças binarias para P(Y >= 1), P(Y >= 2) e P(Y >= 3) e reconstrói
    as 4 probabilidades de classe [p0, p1, p2, p3] com garantia de monotonicidade.
    Nota: se carregares o .pkl num script externo (ex: my_model.py), copia esta classe
    para o aux.py para que o pickle a encontre durante o carregamento.
    """

    def __init__(
        self,
        learning_rate: float = 0.04,
        max_iter: int = 100,
        max_depth: int = 3,
        max_leaf_nodes: int = 8,
        min_samples_leaf: int = 10,
        l2_regularization: float = 1.5,
        max_bins: int = 64,
        max_features: float = 0.4,
        weight_power: float = 0.0,
        random_state: int = 42,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_bins = max_bins
        self.max_features = max_features
        self.weight_power = weight_power
        self.random_state = random_state
        self.classes_ = np.array([0, 1, 2, 3])
        self.estimators_: list[HistGradientBoostingClassifier | float] = []

    def _binary_sample_weights(self, y_bin: np.ndarray) -> np.ndarray | None:
        if self.weight_power <= 0.0:
            return None
        counts = np.bincount(y_bin, minlength=2).astype(float)
        counts = np.maximum(counts, 1.0)
        weights = (len(y_bin) / (2.0 * counts)) ** self.weight_power
        return weights[y_bin]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> OrdinalHGBClassifier:
        self.estimators_ = []
        for threshold in (1, 2, 3):
            y_bin = (y >= threshold).astype(int)
            if len(np.unique(y_bin)) < 2:
                self.estimators_.append(float(y_bin[0]))
                continue

            sw = self._binary_sample_weights(y_bin)
            clf = HistGradientBoostingClassifier(
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                max_depth=self.max_depth,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                max_bins=self.max_bins,
                max_features=self.max_features,
                early_stopping=False,
                random_state=self.random_state + threshold,
            )
            clf.fit(X, y_bin, sample_weight=sw)
            self.estimators_.append(clf)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p_ge = []
        for est in self.estimators_:
            if isinstance(est, float):
                p_ge.append(np.full(len(X), est, dtype=float))
            else:
                p_ge.append(est.predict_proba(X)[:, 1])

        # Enforce cumulative monotonicity: P(Y >= 1) >= P(Y >= 2) >= P(Y >= 3)
        p_ge1 = p_ge[0]
        p_ge2 = np.minimum(p_ge1, p_ge[1])
        p_ge3 = np.minimum(p_ge2, p_ge[2])

        p0 = 1.0 - p_ge1
        p1 = p_ge1 - p_ge2
        p2 = p_ge2 - p_ge3
        p3 = p_ge3

        probs = np.clip(np.column_stack([p0, p1, p2, p3]), 0.0, 1.0)
        row_sums = np.sum(probs, axis=1, keepdims=True)
        return np.where(row_sums > 0, probs / row_sums, 0.25)


def engineer_features_hgb(df: pd.DataFrame) -> pd.DataFrame:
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

    # Missingness flags for satellite data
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

    # Ecological dominance, growth trend (recent 7d vs 30d baseline), and physical interactions
    new_features["CHL_x_DIATO"] = new_features["CHL_mean7"] * new_features["DIATO_mean7"]
    new_features["DIATO_ratio7"] = new_features["DIATO_mean7"] / (new_features["CHL_mean7"] + 1e-5)
    new_features["CHL_trend"] = new_features["CHL_mean7"] - new_features["CHL_mean30"]
    new_features["DIATO_trend"] = new_features["DIATO_mean7"] - new_features["DIATO_mean30"]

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


def _search_best_weights(
    y_true: np.ndarray, y_probs: np.ndarray, weight_grid: np.ndarray, batch_size: int = 512
) -> np.ndarray:
    counts = np.bincount(y_true, minlength=4)
    n_present = max(1, int((counts > 0).sum()))
    class_weights = np.where(counts > 0, 1.0 / (n_present * np.maximum(counts, 1)), 0.0)
    sample_weights = class_weights[y_true]

    best_score = -1.0
    best_w = weight_grid[0]

    for start in range(0, len(weight_grid), batch_size):
        W = weight_grid[start : start + batch_size]
        preds = np.argmax(y_probs[:, None, :] * W[None, :, :], axis=2)
        scores = sample_weights @ (preds == y_true[:, None])

        idx = int(np.argmax(scores))
        if scores[idx] > best_score:
            best_score = float(scores[idx])
            best_w = W[idx]

    return best_w


def tune_class_multipliers_grid(y_true: np.ndarray, y_probs: np.ndarray) -> np.ndarray:
    # Calibracao limpa sem gamma: apenas multiplicadores w com piso w1 >= 1.2
    g1 = np.geomspace(1.2, 6.0, 15)
    g2 = np.geomspace(0.8, 5.0, 15)
    g3 = np.geomspace(0.8, 5.0, 15)
    w1_m, w2_m, w3_m = np.meshgrid(g1, g2, g3, indexing="ij")
    coarse_W = np.column_stack([np.ones(w1_m.size), w1_m.ravel(), w2_m.ravel(), w3_m.ravel()])
    best_w = _search_best_weights(y_true, y_probs, coarse_W)

    f1, f2, f3 = np.meshgrid(
        np.linspace(max(1.2, best_w[1] * 0.70), min(6.0, best_w[1] * 1.30), 11),
        np.linspace(max(0.8, best_w[2] * 0.70), min(5.0, best_w[2] * 1.30), 11),
        np.linspace(max(0.8, best_w[3] * 0.70), min(5.0, best_w[3] * 1.30), 11),
        indexing="ij",
    )
    fine_W = np.column_stack([np.ones(f1.size), f1.ravel(), f2.ravel(), f3.ravel()])
    return _search_best_weights(y_true, y_probs, fine_W)


def _evaluate_cfg_hgb(
    cfg: dict,
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    inner_splits: list[tuple[int, np.ndarray, np.ndarray]],
    random_state: int = 42,
):
    oof_true, oof_probs = [], []

    for _, train_idx, val_idx in inner_splits:
        y_tr = Y_all.iloc[train_idx].values
        clf = OrdinalHGBClassifier(random_state=random_state, **cfg)
        clf.fit(X_all.iloc[train_idx], y_tr)
        oof_true.append(Y_all.iloc[val_idx].values)
        oof_probs.append(clf.predict_proba(X_all.iloc[val_idx]))

    y_true_oof = np.concatenate(oof_true)
    y_probs_oof = np.concatenate(oof_probs, axis=0)

    multipliers = tune_class_multipliers_grid(y_true_oof, y_probs_oof)
    tuned_oof_bacc = balanced_accuracy_score(
        y_true_oof, np.argmax(y_probs_oof * multipliers, axis=1)
    )
    return cfg, float(tuned_oof_bacc), multipliers


def tune_hyperparameters_hgb(
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    inner_splits: list[tuple[int, np.ndarray, np.ndarray]],
    param_grid: list[dict],
    n_jobs: int = -1,
):
    results = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_cfg_hgb)(cfg, X_all, Y_all, inner_splits)
        for cfg in param_grid
    )
    return max(results, key=lambda r: r[1])


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    Y_all = df["PN"]
    clusters_all = df["spatial_cluster"].values
    years = df["Date"].dt.year.values
    X_all = engineer_features_hgb(df)
    X_all = missing_value_count(X_all)

    PREPROCESSING_TAG = (
        "Ordinal-HGB (3 cumulative heads) + max_features[0.3,0.5] + max_depth[3,4] + "
        "CHL/DIATO_trend + DIATO_ratio7 + missing_value_count + "
        "light weight_power[0.0,0.35] + no gamma + OOF multipliers (w1>=1.2) + nested CV"
    )

    # 64 configuracoes estocasticas regularizadas (3 cabecas ordinais por configuracao)
    param_grid = [
        {
            "learning_rate": lr,
            "max_iter": iters,
            "max_depth": depth,
            "max_leaf_nodes": 8,
            "min_samples_leaf": min_leaf,
            "l2_regularization": 1.5,
            "max_bins": 64,
            "max_features": mf,
            "weight_power": wp,
        }
        for lr in [0.03, 0.05]
        for iters in [80, 140]
        for depth in [3, 4]
        for min_leaf in [5, 12]
        for mf in [0.3, 0.5]
        for wp in [0.0, 0.35]
    ]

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

        best_cfg, inner_val_bacc, best_multipliers = tune_hyperparameters_hgb(
            X_all, Y_all, inner_splits, param_grid
        )

        # Avaliacao exterior no ano test_yr completamente isolado
        test_mask = years == test_yr
        y_tr_outer = Y_all.iloc[~test_mask].values

        outer_model = OrdinalHGBClassifier(random_state=random_state, **best_cfg)
        outer_model.fit(X_all.iloc[~test_mask], y_tr_outer)

        probs_test = outer_model.predict_proba(X_all.iloc[test_mask])

        y_te_true = Y_all.iloc[test_mask].values
        y_te_pred_raw = np.argmax(probs_test, axis=1)
        y_te_pred_tuned = np.argmax(probs_test * best_multipliers, axis=1)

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
            "best_cfg": best_cfg,
            "multipliers": best_multipliers,
        })

        print(
            f"Test Year {test_yr} (n={len(y_te_true)}) | "
            f"Raw Test BAcc: {raw_test_bacc:.4f} | "
            f"Tuned Test BAcc: {tuned_test_bacc:.4f} | "
            f"Multipliers: {np.round(best_multipliers, 3)} | "
            f"Params: {best_cfg}"
        )

    total_test_samples = sum(r["n_samples"] for r in outer_results)
    nested_raw_test_bacc = sum(
        (r["n_samples"] / total_test_samples) * r["raw_test_bacc"] for r in outer_results
    )
    nested_tuned_test_bacc = sum(
        (r["n_samples"] / total_test_samples) * r["tuned_test_bacc"] for r in outer_results
    )

    best_fold = max(outer_results, key=lambda r: r["inner_val_bacc"])
    final_cfg = best_fold["best_cfg"]
    final_multipliers = best_fold["multipliers"]

    y_true_test_all = np.concatenate(all_test_true)
    y_pred_test_all = np.concatenate(all_test_pred_tuned)
    clusters_test_all = np.concatenate(all_test_clusters)
    labels = [0, 1, 2, 3]

    print("\n=== Nested Test Summary (Stochastic Ordinal-HGB Classifier) ===")
    print(f"Elapsed Time             : {time.time() - t0:.1f}s")
    print(f"Weighted Raw Test BAcc   : {nested_raw_test_bacc:.4f}")
    print(f"Weighted Tuned Test BAcc : {nested_tuned_test_bacc:.4f}")
    print(f"Final Hyperparameters    : {final_cfg}")
    print(f"Final Multipliers        : {np.round(final_multipliers, 3)}")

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
            f"--- Test Confusion Matrix - Cluster {cluster_id} "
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

    # Treino final em 100% dos dados com os hiperparametros vencedores
    final_model = OrdinalHGBClassifier(random_state=random_state, **final_cfg)
    final_model.fit(X_all, Y_all.values)

    model_artifact = {
        "model": final_model,
        "cols": list(X_all.columns),
        "class_multipliers": final_multipliers,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)

    log_experiment(
        model_type="OrdinalHistGradientBoostingClassifier",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=nested_tuned_test_bacc,
        best_params={
            "random_state": random_state,
            "multipliers": [round(float(x), 4) for x in final_multipliers],
            **final_cfg,
        },
    )


if __name__ == "__main__":
    main()
# python train_HGB.py --data ../../data/classification_task2_train.csv --output ../best_model/model_hgb.pkl