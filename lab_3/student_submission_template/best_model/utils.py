"""Auxiliary prediction functions imported by my_model.py."""

from __future__ import annotations

import numpy as np
import pandas as pd


def month_sine(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Month" in df.columns:
        month = df["Month"]
    else:
        month = pd.to_datetime(df["Date"]).dt.month

    df["Month_sine"] = np.sin(2 * np.pi * month / 12)
    df["Month_cos"] = np.cos(2 * np.pi * month / 12)
    df = df.drop(columns=["Month"], errors="ignore")
    return df


def trimester_sine(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    doy = pd.to_datetime(df["Date"]).dt.dayofyear
    df["timester_sin"] = np.sin(8 * np.pi * doy / 365.25)
    df["trimester_cos"] = np.cos(8 * np.pi * doy / 365.25)
    return df


def apply_target_maps(
    X: pd.DataFrame,
    season_map: dict,
    cluster_map: dict,
    inter_map: dict,
    prior: float,
) -> pd.DataFrame:
    X_out = X.copy()
    inter_col = X_out["Season"].astype(str) + "_" + X_out["spatial_cluster"].astype(str)

    X_out["Season"] = X_out["Season"].map(season_map).fillna(prior).astype(float)
    X_out["spatial_cluster"] = X_out["spatial_cluster"].map(cluster_map).fillna(prior).astype(float)
    X_out["season_cluster_risk"] = inter_col.map(inter_map).fillna(prior).astype(float)
    return X_out


def apply_blend(p_lr: np.ndarray, p_hgb: np.ndarray, w_lr: float, mode: str) -> np.ndarray:
    eps = 1e-6
    p_lr_c = np.clip(p_lr, eps, 1.0 - eps)
    p_hgb_c = np.clip(p_hgb, eps, 1.0 - eps)

    if mode == "logit":
        logit_lr = np.log(p_lr_c / (1.0 - p_lr_c))
        logit_hgb = np.log(p_hgb_c / (1.0 - p_hgb_c))
        blended_logit = w_lr * logit_lr + (1.0 - w_lr) * logit_hgb
        return 1.0 / (1.0 + np.exp(-blended_logit))
    if mode == "geom":
        return (p_lr_c ** w_lr) * (p_hgb_c ** (1.0 - w_lr))
    return w_lr * p_lr + (1.0 - w_lr) * p_hgb


def build_feature_sets(
    df: pd.DataFrame,
    season_map: dict,
    cluster_map: dict,
    inter_map: dict,
    prior: float,
):
    dates = pd.to_datetime(df["Date"])

    # HGB features (Blend A: smoothed target encoding + Doy + abs_UI + chl_snr)
    hgb_drop = ["Date", "HAB", "Year", "Month", "Day", "YDOY"]
    df_hgb = df.copy()
    df_hgb["abs_UI"] = np.abs(df_hgb["UI"])
    df_hgb["chl_snr"] = df_hgb["CHL"] / (df_hgb["CHL_uncertainty"] + 1e-6)
    df_hgb["Doy"] = dates.dt.dayofyear
    df_hgb = apply_target_maps(df_hgb, season_map, cluster_map, inter_map, prior)
    X_hgb = df_hgb.drop(columns=hgb_drop, errors="ignore").copy()
    hgb_cols = list(X_hgb.columns)

    # LR features
    df_lr = month_sine(df.copy())
    df_lr = trimester_sine(df_lr)

    for c in range(6):
        df_lr[f"cluster_{c}"] = (df_lr["spatial_cluster"] == c).astype(float)

    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df_lr[f"season_{s}"] = (df_lr["Season"] == s).astype(float)

    df_lr["YDOY_sin"] = np.sin(2 * np.pi * dates.dt.dayofyear / 365.25)

    lr_drop = [
        "CHL",
        "CHL_uncertainty",
        "Date",
        "HAB",
        "Year",
        "Day",
        "Season",
        "spatial_cluster",
    ]
    X_lr = df_lr.drop(columns=lr_drop, errors="ignore").copy()

    binary_cols = [c for c in X_lr.columns if c.startswith(("cluster_", "season_"))]
    num_cols = [c for c in X_lr.columns if c not in binary_cols]

    return X_lr, num_cols, binary_cols, X_hgb, hgb_cols