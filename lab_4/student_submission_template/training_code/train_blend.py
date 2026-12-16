from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import time

from aux import (
    flag_chl,
    log_experiment,
    missing_value_count,
    month_sine,
    read_table,
    rolling_averages,
    trimester_sine,
)
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

SAT_PREFIXES = (
    "CHL", "DIATO", "DINO", "HAPTO", "GREEN",
    "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO",
)


class OrdinalHGBClassifier:
    """
    Classificador Ordinal Acumulado (3 cabecas binarias: P(Y >= 1), P(Y >= 2), P(Y >= 3))
    com os hiperparametros exatos do log de 0.4036.
    Nota: para carregar o .pkl no my_model.py, coloca esta classe tambem no aux.py.
    """

    def __init__(
        self,
        learning_rate: float = 0.05,
        max_iter: int = 80,
        max_depth: int = 3,
        max_leaf_nodes: int = 8,
        min_samples_leaf: int = 5,
        l2_regularization: float = 1.5,
        max_bins: int = 64,
        max_features: float = 0.5,
        weight_power: float = 0.35,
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

        p_ge1 = p_ge[0]
        p_ge2 = np.minimum(p_ge1, p_ge[1])
        p_ge3 = np.minimum(p_ge2, p_ge[2])

        probs = np.clip(
            np.column_stack([1.0 - p_ge1, p_ge1 - p_ge2, p_ge2 - p_ge3, p_ge3]),
            0.0,
            1.0,
        )
        row_sums = np.sum(probs, axis=1, keepdims=True)
        return np.where(row_sums > 0, probs / row_sums, 0.25)


def build_features_mlp(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Engenharia de features exata do train_NN.py (log 0.3983)."""
    df = df.copy()
    df = rolling_averages(df)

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
        if ("_uncertainty" in c)
        or (c.startswith(SAT_PREFIXES) and "_lag" in c and not c.endswith(keep_lags))
    ]

    X_mlp = df.drop(
        columns=["Date", "PN", "Year", "Month", "Day", "Season", "spatial_cluster"] + noisy_cols
    )
    X_mlp = missing_value_count(X_mlp)

    binary_cols = [c for c in X_mlp.columns if c.startswith(("cluster_", "season_", "CHL_flag"))]
    chl_cols = [c for c in X_mlp.columns if c.startswith(SAT_PREFIXES) and c not in binary_cols]
    num_cols = [c for c in X_mlp.columns if c not in binary_cols + chl_cols]
    return X_mlp, chl_cols, num_cols, binary_cols


def build_features_rf(df: pd.DataFrame) -> pd.DataFrame:
    """Engenharia de features exata do train_forest.py (log 0.4404)."""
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

    df["CHL_valid"] = df["CHL_lag0"].notna().astype(float)
    df["PHYTO_valid"] = df["DIATO_lag0"].notna().astype(float)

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
    new_features["CHL_x_DIATO"] = new_features["CHL_mean7"] * new_features["DIATO_mean7"]

    if "SST_lag0" in df.columns and "SST_lag7" in df.columns:
        new_features["SST_diff_7"] = df["SST_lag0"] - df["SST_lag7"]
    ui_cols_15 = [f"UI_lag{i}" for i in range(16) if f"UI_lag{i}" in df.columns]
    if ui_cols_15:
        new_features["UI_sum_15"] = df[ui_cols_15].sum(axis=1)

    df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)

    cols_to_drop = []
    for c in df.columns:
        if "_uncertainty" in c or c.startswith(("NANO_", "PICO_")):
            cols_to_drop.append(c)
        elif "_lag" in c:
            lag_num = int(c.split("_lag")[1])
            if not c.startswith(("SST_", "UI_")) and lag_num > 0:
                cols_to_drop.append(c)

    meta_cols = ["Date", "PN", "Year", "Month", "Day", "YDOY", "Season", "spatial_cluster"]
    return df.drop(columns=[c for c in set(cols_to_drop + meta_cols) if c in df.columns])


def build_features_hgb(df: pd.DataFrame) -> pd.DataFrame:
    """Engenharia de features exata do train_HGB.py (log 0.4036)."""
    df = df.copy()
    df = month_sine(df)
    df = trimester_sine(df)

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["YDOY_cos"] = np.cos(2 * np.pi * doy / 365.25)

    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)
    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df[f"season_{s}"] = (df["Season"] == s).astype(float)

    df["CHL_valid"] = df["CHL_lag0"].notna().astype(float)
    df["PHYTO_valid"] = df["DIATO_lag0"].notna().astype(float)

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

    keep_phys_lags = {0, 3, 7, 14, 21, 30}
    cols_to_drop = []
    for c in df.columns:
        if "_uncertainty" in c or c.startswith(("NANO_", "PICO_")):
            cols_to_drop.append(c)
        elif "_lag" in c:
            lag_num = int(c.split("_lag")[1])
            if c.startswith(("SST_", "UI_")):
                if lag_num not in keep_phys_lags:
                    cols_to_drop.append(c)
            elif lag_num > 0:
                cols_to_drop.append(c)

    meta_cols = ["Date", "PN", "Year", "Month", "Day", "YDOY", "Season", "spatial_cluster"]
    X_hgb = df.drop(columns=[c for c in set(cols_to_drop + meta_cols) if c in df.columns])
    return missing_value_count(X_hgb)


def prepare_mlp_split(
    X: pd.DataFrame,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    chl_cols: list[str],
    num_cols: list[str],
    binary_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, StandardScaler, StandardScaler | None]:
    """Escalonamento exato do train_NN.py (sem Pipeline e sem data leakage)."""
    X_tr = X.iloc[train_idx]
    X_ev = X.iloc[eval_idx]

    num_scaler = StandardScaler()
    X_tr_num = num_scaler.fit_transform(X_tr[num_cols])
    X_ev_num = num_scaler.transform(X_ev[num_cols])

    if chl_cols:
        chl_scaler = StandardScaler()
        X_tr_chl = np.nan_to_num(chl_scaler.fit_transform(X_tr[chl_cols]), nan=0.0)
        X_ev_chl = np.nan_to_num(chl_scaler.transform(X_ev[chl_cols]), nan=0.0)

        X_tr_mat = np.hstack([X_tr_chl, X_tr_num, X_tr[binary_cols].values])
        X_ev_mat = np.hstack([X_ev_chl, X_ev_num, X_ev[binary_cols].values])
    else:
        chl_scaler = None
        X_tr_mat = np.hstack([X_tr_num, X_tr[binary_cols].values])
        X_ev_mat = np.hstack([X_ev_num, X_ev[binary_cols].values])

    return X_tr_mat, X_ev_mat, num_scaler, chl_scaler


def fit_mlp_fixed_epochs(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    n_epochs: int = 52,
    random_state: int = 42,
) -> MLPClassifier:
    """Treino exato do MLP vencedor (log 0.3983: hidden=(16,), relu, alpha=10, 52 epochs)."""
    model = MLPClassifier(
        hidden_layer_sizes=(16,),
        activation="relu",
        solver="adam",
        alpha=10.0,
        early_stopping=False,
        random_state=random_state,
    )
    classes = np.array([0, 1, 2, 3])
    for epoch in range(1, max(1, n_epochs) + 1):
        if epoch == 1:
            model.partial_fit(X_tr, Y_tr, classes=classes)
        else:
            model.partial_fit(X_tr, Y_tr)
    return model


def make_rf() -> RandomForestClassifier:
    """Hiperparametros exatos do RF vencedor (log 0.4404)."""
    return RandomForestClassifier(
        n_estimators=50,
        criterion="gini",
        class_weight="balanced_subsample",
        max_depth=None,
        max_features=0.5,
        min_samples_leaf=3,
        min_samples_split=2,
        n_jobs=-1,
        random_state=42,
    )


def make_hgb() -> OrdinalHGBClassifier:
    """Hiperparametros exatos do Ordinal-HGB vencedor (log 0.4036)."""
    return OrdinalHGBClassifier(
        learning_rate=0.05,
        max_iter=80,
        max_depth=3,
        max_leaf_nodes=8,
        min_samples_leaf=5,
        l2_regularization=1.5,
        max_bins=64,
        max_features=0.5,
        weight_power=0.35,
        random_state=42,
    )


def _predict_proba_aligned(clf, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    raw_probs = clf.predict_proba(X)
    aligned = np.zeros((len(X), 4), dtype=float)
    for idx, cls_label in enumerate(clf.classes_):
        aligned[:, int(cls_label)] = raw_probs[:, idx]
    return aligned


def _scale_rf_probs(probs_rf: np.ndarray, gamma: float = 0.75) -> np.ndarray:
    scaled = np.power(np.clip(probs_rf, 1e-6, 1.0), gamma)
    return scaled / np.sum(scaled, axis=1, keepdims=True)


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
    # Grelha conservadora alinhada com o train_NN.py (evita overfitting de multiplicadores extremos)
    grid_1 = np.geomspace(0.7, 4.5, 15)
    g1, g2, g3 = np.meshgrid(grid_1, grid_1, grid_1, indexing="ij")
    coarse_W = np.column_stack([np.ones(g1.size), g1.ravel(), g2.ravel(), g3.ravel()])
    best_w = _search_best_weights(y_true, y_probs, coarse_W)

    f1, f2, f3 = np.meshgrid(
        np.linspace(max(0.7, best_w[1] * 0.75), min(4.5, best_w[1] * 1.25), 9),
        np.linspace(max(0.7, best_w[2] * 0.75), min(4.5, best_w[2] * 1.25), 9),
        np.linspace(max(0.7, best_w[3] * 0.75), min(4.5, best_w[3] * 1.25), 9),
        indexing="ij",
    )
    fine_W = np.column_stack([np.ones(f1.size), f1.ravel(), f2.ravel(), f3.ravel()])
    return _search_best_weights(y_true, y_probs, fine_W)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    Y_all = df["PN"]
    years = df["Date"].dt.year.values

    X_mlp, chl_cols, num_cols, binary_cols = build_features_mlp(df)
    X_rf = build_features_rf(df)
    X_hgb = build_features_hgb(df)

    # Combinacoes fixas (w_mlp, w_rf, w_hgb) avaliadas de forma consistente nos 3 anos de teste
    blend_presets = {
        "MLP_only (1.00, 0.00, 0.00)": (1.00, 0.00, 0.00),
        "RF_only  (0.00, 1.00, 0.00)": (0.00, 1.00, 0.00),
        "HGB_only (0.00, 0.00, 1.00)": (0.00, 0.00, 1.00),
        "MLP+RF   (0.50, 0.50, 0.00)": (0.50, 0.50, 0.00),
        "MLP+RF   (0.40, 0.60, 0.00)": (0.40, 0.60, 0.00),
        "MLP+RF   (0.60, 0.40, 0.00)": (0.60, 0.40, 0.00),
        "RF+HGB   (0.00, 0.60, 0.40)": (0.00, 0.60, 0.40),
        "RF+HGB   (0.00, 0.50, 0.50)": (0.00, 0.50, 0.50),
        "MLP+HGB  (0.50, 0.00, 0.50)": (0.50, 0.00, 0.50),
        "3-Model  (0.34, 0.33, 0.33)": (0.34, 0.33, 0.33),
        "3-Model  (0.30, 0.45, 0.25)": (0.30, 0.45, 0.25),
        "3-Model  (0.40, 0.40, 0.20)": (0.40, 0.40, 0.20),
    }

    val_years = [2013, 2016, 2018, 2019]
    test_years = [2016, 2018, 2019]

    # Pre-calcula as probabilidades OOF e de Teste dos 3 modelos em cada outer fold
    fold_cache = []
    for test_yr in test_years:
        inner_val_years = [yr for yr in val_years if yr != test_yr]
        oof_true, oof_p_mlp, oof_p_rf, oof_p_hgb = [], [], [], []

        for val_yr in inner_val_years:
            tr_idx = np.where((years != test_yr) & (years != val_yr))[0]
            va_idx = np.where(years == val_yr)[0]
            y_tr = Y_all.iloc[tr_idx].values

            X_tr_mlp, X_va_mlp, _, _ = prepare_mlp_split(
                X_mlp, tr_idx, va_idx, chl_cols, num_cols, binary_cols
            )
            mlp = fit_mlp_fixed_epochs(X_tr_mlp, y_tr, n_epochs=52)
            rf = make_rf().fit(X_rf.iloc[tr_idx], y_tr)
            hgb = make_hgb().fit(X_hgb.iloc[tr_idx], y_tr)

            oof_true.append(Y_all.iloc[va_idx].values)
            oof_p_mlp.append(_predict_proba_aligned(mlp, X_va_mlp))
            oof_p_rf.append(_scale_rf_probs(_predict_proba_aligned(rf, X_rf.iloc[va_idx]), gamma=0.75))
            oof_p_hgb.append(hgb.predict_proba(X_hgb.iloc[va_idx]))

        test_mask = years == test_yr
        tr_outer_idx = np.where(~test_mask)[0]
        te_outer_idx = np.where(test_mask)[0]
        y_tr_outer = Y_all.iloc[tr_outer_idx].values
        y_te_true = Y_all.iloc[te_outer_idx].values

        X_tr_mlp_out, X_te_mlp_out, _, _ = prepare_mlp_split(
            X_mlp, tr_outer_idx, te_outer_idx, chl_cols, num_cols, binary_cols
        )
        outer_mlp = fit_mlp_fixed_epochs(X_tr_mlp_out, y_tr_outer, n_epochs=52)
        outer_rf = make_rf().fit(X_rf.iloc[tr_outer_idx], y_tr_outer)
        outer_hgb = make_hgb().fit(X_hgb.iloc[tr_outer_idx], y_tr_outer)

        fold_cache.append({
            "test_yr": test_yr,
            "n_samples": len(y_te_true),
            "y_oof": np.concatenate(oof_true),
            "p_mlp_oof": np.concatenate(oof_p_mlp, axis=0),
            "p_rf_oof": np.concatenate(oof_p_rf, axis=0),
            "p_hgb_oof": np.concatenate(oof_p_hgb, axis=0),
            "y_te": y_te_true,
            "p_mlp_te": _predict_proba_aligned(outer_mlp, X_te_mlp_out),
            "p_rf_te": _scale_rf_probs(_predict_proba_aligned(outer_rf, X_rf.iloc[te_outer_idx]), gamma=0.75),
            "p_hgb_te": outer_hgb.predict_proba(X_hgb.iloc[te_outer_idx]),
        })

    total_test_samples = sum(f["n_samples"] for f in fold_cache)
    summary_rows = []
    preset_details = {}

    print("\n=== Avaliacao de Combinacoes Fixas na Nested CV (2016, 2018, 2019) ===")
    for name, (wm, wr, wh) in blend_presets.items():
        inner_scores = []
        weighted_test_bacc = 0.0
        all_te_true = []
        all_te_pred = []
        fold_mults = []

        for f in fold_cache:
            p_blend_oof = wm * f["p_mlp_oof"] + wr * f["p_rf_oof"] + wh * f["p_hgb_oof"]
            mults = tune_class_multipliers_grid(f["y_oof"], p_blend_oof)
            in_bacc = float(
                balanced_accuracy_score(f["y_oof"], np.argmax(p_blend_oof * mults, axis=1))
            )

            p_blend_te = wm * f["p_mlp_te"] + wr * f["p_rf_te"] + wh * f["p_hgb_te"]
            te_preds = np.argmax(p_blend_te * mults, axis=1)
            te_bacc = float(balanced_accuracy_score(f["y_te"], te_preds))

            inner_scores.append(in_bacc)
            weighted_test_bacc += (f["n_samples"] / total_test_samples) * te_bacc
            all_te_true.append(f["y_te"])
            all_te_pred.append(te_preds)
            fold_mults.append((in_bacc, mults))

        mean_inner_bacc = float(np.mean(inner_scores))
        best_mults_for_preset = max(fold_mults, key=lambda x: x[0])[1]

        summary_rows.append({
            "Combinacao": name,
            "Mean_Inner_OOF_BAcc": round(mean_inner_bacc, 4),
            "Weighted_Test_BAcc": round(weighted_test_bacc, 4),
        })
        preset_details[name] = {
            "weights": (wm, wr, wh),
            "mean_inner_bacc": mean_inner_bacc,
            "weighted_test_bacc": weighted_test_bacc,
            "multipliers": best_mults_for_preset,
            "y_true": np.concatenate(all_te_true),
            "y_pred": np.concatenate(all_te_pred),
        }

    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    # Seleciona a combinacao fixa vencedora pela validacao interna media (sem fuga do teste)
    best_name = max(preset_details, key=lambda k: preset_details[k]["mean_inner_bacc"])
    best_info = preset_details[best_name]
    final_weights = best_info["weights"]
    final_multipliers = best_info["multipliers"]

    print(f"\n=== Combinacao Fixa Selecionada (via Inner OOF): {best_name} ===")
    print(f"Elapsed Time             : {time.time() - t0:.1f}s")
    print(f"Mean Inner OOF BAcc      : {best_info['mean_inner_bacc']:.4f}")
    print(f"Weighted Nested Test BAcc: {best_info['weighted_test_bacc']:.4f}")
    print(f"Final Blend Weights      : MLP={final_weights[0]}, RF={final_weights[1]}, HGB={final_weights[2]}")
    print(f"Final Multipliers        : {np.round(final_multipliers, 3)}")

    labels = [0, 1, 2, 3]
    print("\n--- Overall Test Confusion Matrix (Row-Normalized Recall) ---")
    print(
        pd.DataFrame(
            confusion_matrix(best_info["y_true"], best_info["y_pred"], labels=labels, normalize="true"),
            index=[f"True_{i}" for i in labels],
            columns=[f"Pred_{i}" for i in labels],
        ).round(3),
        "\n",
    )

    # Treino final em 100% dos dados (sem Pipeline)
    final_num_scaler = StandardScaler()
    X_full_num = final_num_scaler.fit_transform(X_mlp[num_cols])
    if chl_cols:
        final_chl_scaler = StandardScaler()
        X_full_chl = np.nan_to_num(final_chl_scaler.fit_transform(X_mlp[chl_cols]), nan=0.0)
        X_full_mlp_mat = np.hstack([X_full_chl, X_full_num, X_mlp[binary_cols].values])
    else:
        final_chl_scaler = None
        X_full_mlp_mat = np.hstack([X_full_num, X_mlp[binary_cols].values])

    final_mlp = fit_mlp_fixed_epochs(X_full_mlp_mat, Y_all.values, n_epochs=52)
    final_rf = make_rf().fit(X_rf, Y_all.values)
    final_hgb = make_hgb().fit(X_hgb, Y_all.values)

    model_artifact = {
        "mlp_model": final_mlp,
        "mlp_num_scaler": final_num_scaler,
        "mlp_chl_scaler": final_chl_scaler,
        "mlp_chl_cols": chl_cols,
        "mlp_num_cols": num_cols,
        "mlp_binary_cols": binary_cols,
        "rf_model": final_rf,
        "cols_rf": list(X_rf.columns),
        "rf_gamma": 0.75,
        "hgb_model": final_hgb,
        "cols_hgb": list(X_hgb.columns),
        "blend_weights": final_weights,
        "class_multipliers": final_multipliers,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)

    log_experiment(
        model_type="FixedBlend_MLP_RF_OrdinalHGB",
        preprocessing_tag="No-Pipeline exact prepare_split (MLP 0.3983) + RF (0.4404) + OrdinalHGB (0.4036) + fixed blend weights + nested CV",
        val_bacc=best_info["weighted_test_bacc"],
        best_params={
            "selected_preset": best_name,
            "blend_weights": list(final_weights),
            "multipliers": [round(float(x), 4) for x in final_multipliers],
        },
    )


if __name__ == "__main__":
    main()
# python train_blend.py --data ../../data/classification_task2_train.csv --output ../best_model/model_blend.pkl