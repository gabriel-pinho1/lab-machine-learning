"""Auxiliary prediction functions imported by my_model.py."""

from __future__ import annotations

from typing import Any
import pandas as pd
import numpy as np


N_CLASSES = 4
SEASON_NAMES = ("winter", "spring", "summer", "autumn")


def get_seasons(dates: pd.Series) -> np.ndarray:
    months = pd.to_datetime(dates, errors="coerce").dt.month
    return np.array([
        SEASON_NAMES[(int(m) % 12) // 3] if pd.notna(m) else "unknown"
        for m in months
    ])


def engineer_features(df: pd.DataFrame, use_bio: bool = False) -> pd.DataFrame:
    df = df.copy()
    dates = pd.to_datetime(df["Date"], errors="coerce")

    doy = dates.dt.dayofyear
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

    # Satellite biological features, excluding NANO/PICO duplicates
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

    # Drop uncertainties, duplicates, sparse bio lags > 0, and raw metadata/target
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


def apply_medians(X: pd.DataFrame, seasons: np.ndarray, medians: dict[str, Any]) -> np.ndarray:
    """Fill missing or non-finite values with seasonal medians (fallback: global -> 0.0)."""
    X_imp = X.apply(pd.to_numeric, errors="coerce").astype(float)
    X_imp = X_imp.replace([np.inf, -np.inf], np.nan)
    global_med = pd.Series(medians["global"], dtype=float).reindex(X_imp.columns).fillna(0.0)

    for s in np.unique(seasons):
        s_mask = seasons == s
        raw_season = medians["by_season"].get(str(s), {})
        fill_vals = pd.Series(raw_season, dtype=float).reindex(X_imp.columns).fillna(global_med)
        X_imp.loc[s_mask] = X_imp.loc[s_mask].fillna(fill_vals)

    return X_imp.fillna(global_med).to_numpy(dtype=float)


def predict_proba_aligned(clf: Any, X_arr: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Return an (N, n_classes) probability matrix aligned to class labels [0..n_classes-1]."""
    raw = clf.predict_proba(X_arr)
    aligned = np.zeros((len(X_arr), n_classes), dtype=float)
    for idx, cls_label in enumerate(clf.classes_):
        aligned[:, int(cls_label)] = raw[:, idx]
    return aligned


def apply_multipliers(probs: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Predict class labels using probability multipliers: argmax_c (w_c * p_c)."""
    w_arr = np.asarray(w, dtype=float)
    return np.argmax(probs * w_arr[None, :], axis=1)