"""Auxiliary prediction functions imported by my_model.py."""

from __future__ import annotations

from typing import Any
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

def month_sine(df: pd.DataFrame):
    df = df.copy()

    df["Month_sine"] = np.sin(2*np.pi*df["Month"]/12)
    df["Month_cos"] = np.cos(2*np.pi*df["Month"]/12)

    df = df.drop(columns=["Month"])
    
    return df


def trimester_sine(df: pd.DataFrame):
    df = df.copy()
    doy = df["Date"].dt.dayofyear
    df["timester_sin"] = np.sin(8 * np.pi * doy / 365.25)
    df["trimester_cos"] = np.cos(8 * np.pi * doy / 365.25)
    return df


def apply_blend(p_lr: np.ndarray, p_hgb: np.ndarray, w_lr: float, mode: str):

  return w_lr * (p_lr ** 2) + (1 - w_lr) * (p_hgb ** 2)



def build_feature_sets(df: pd.DataFrame):

  # HGB features
  hgb_drop = ["Date", "HAB", "Year", "Month", "Day", "YDOY"]
  df_hgb = df.copy()
  df_hgb["abs_UI"] = np.abs(df_hgb["UI"])
  df_hgb["chl_snr"] = df_hgb["CHL"] / (df_hgb["CHL_uncertainty"] + 1e-6)
  doy = df_hgb["Date"].dt.dayofyear
  df_hgb["Doy"] =  doy 
  X_hgb = df_hgb.drop(columns=hgb_drop, errors="ignore").copy()
  hgb_cols = list(X_hgb.columns)

  # LR features
  df_lr = month_sine(df.copy())
  df_lr = trimester_sine(df_lr)

  for c in range(6):
    df_lr[f"cluster_{c}"] = (df_lr["spatial_cluster"] == c).astype(float)

  for s in ["Winter", "Spring", "Summer", "Fall"]:
    df_lr[f"season_{s}"] = (df_lr["Season"] == s).astype(float)

  doy = df_lr["Date"].dt.dayofyear
  df_lr["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)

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

