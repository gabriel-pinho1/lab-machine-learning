from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime
import csv
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer
from sklearn.base import BaseEstimator, ClassifierMixin, clone

DATE = "Date"
DEFAULT_REGISTRY_PATH = Path("experiment_registry.csv")
def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_excel(path, sheet_name="Sheet1") if path.suffix.lower() == ".xlsx" else pd.read_csv(path)
    df[DATE] = pd.to_datetime(df[DATE])
    return df.sort_values(DATE).reset_index(drop=True)

def month_sine(df: pd.DataFrame):
    df = df.copy()

    df["Month_sine"] = np.sin(2*np.pi*df["Month"]/12)
    df["Month_cos"] = np.cos(2*np.pi*df["Month"]/12)

    df = df.drop(columns=["Month"])
    
    return df


def cluster_ydoy_interactions(df: pd.DataFrame):
  df = df.copy()
  for c in range(6):
    df[f"cluster_{c}_ydoy_sin"] = df[f"cluster_{c}"] * df["YDOY_sin"]
    df[f"cluster_{c}_ydoy_cos"] = df[f"cluster_{c}"] * df["YDOY"]
  return df

def biannual_sine(df: pd.DataFrame):
    df = df.copy()
    doy = df["Date"].dt.dayofyear
    df["bianual_sin"] = np.sin(4 * np.pi * doy / 365.25)
    df["Bianual_cos"] = np.cos(4 * np.pi * doy / 365.25)

    
    
    return df

def trimester_sine(df: pd.DataFrame):
    df = df.copy()
    doy = df["Date"].dt.dayofyear
    df["timester_sin"] = np.sin(8 * np.pi * doy / 365.25)
    df["trimester_cos"] = np.cos(8 * np.pi * doy / 365.25)
    return df



def flag_chl(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()
  df["CHL_flag"] = df["CHL_lag0"].notna().astype(float)
  return df

def log_chl(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()
  df["CHL"] = np.log1p(df["CHL"])
  return df

def SST_UI_SST_Square(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SST_UI_inter"] = df["SST"] * df["UI"]
    df["SST_squared"] = df["SST"] ** 2
    return df

def rolling_averages(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sat_prefixes = (
              "CHL", "DIATO", "DINO", "HAPTO", "GREEN",
              "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO",
          )
    for var in sat_prefixes:
    # Recent window: lags 1 to 7
        recent_cols = [f"{var}_lag{i}" for i in range(1, 8) if f"{var}_lag{i}" in df.columns]
    if recent_cols:
        df[f"{var}_roll7_mean"] = df[recent_cols].mean(axis=1, skipna=True)

    # Longer window: lags 8 to 30
        older_cols = [f"{var}_lag{i}" for i in range(8, 31) if f"{var}_lag{i}" in df.columns]
    if older_cols:
        df[f"{var}_roll30_mean"] = df[older_cols].mean(axis=1, skipna=True)
    return df

def missing_value_count(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["missing_values"] = df.isna().sum(axis=1).astype(float)
    return df


def log_experiment(
    
    model_type: str,
    preprocessing_tag: str,
    val_bacc: float,
    best_params: dict,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> None:
    #Appends model metrics, hyperparameters, and preprocessing labels to a registry CSV.
    registry_path = Path(registry_path)
    file_exists = registry_path.exists()

    fieldnames = [
        "timestamp",
        "model_type",
        "preprocessing_pipeline",
        "val_bacc",
        "best_hyperparameters",
    ]

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_type": model_type,
        "preprocessing_pipeline": preprocessing_tag,
        "val_bacc": f"{val_bacc:.4f}",
        "best_hyperparameters": str(best_params),
    }

    with open(registry_path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)

    print(f"Experiment logged to: {registry_path}")

def annual_harmonics(df: pd.DataFrame, ks=(2, 3)):
    df = df.copy()
    doy = df["Date"].dt.dayofyear
    for k in ks:
        df[f"h{k}_sin"] = np.sin(2 * np.pi * k * doy / 365.25)
        df[f"h{k}_cos"] = np.cos(2 * np.pi * k * doy / 365.25)
    return df

def cluster_season_interactions(df: pd.DataFrame, clusters=(0, 4, 5)):
    df = df.copy()
    doy = df["Date"].dt.dayofyear
    s = np.sin(2 * np.pi * doy / 365.25)
    c = np.cos(2 * np.pi * doy / 365.25)
    for k in clusters:
        m = (df["spatial_cluster"] == k).astype(float)
        df[f"int_c{k}_sin"] = m * s
        df[f"int_c{k}_cos"] = m * c
    return df


def ui_split(df: pd.DataFrame):
    df = df.copy()
    df["UI_pos"] = df["UI"].clip(lower=0)
    df["UI_neg"] = (-df["UI"]).clip(lower=0)
    return df



class OrdinalClassifier(BaseEstimator, ClassifierMixin):
    """
    Implements Frank & Hall (2001) ordinal classification for ordered classes {0, 1, 2, 3}.
    Trains 3 cumulative binary classifiers: P(Y >= 1), P(Y >= 2), and P(Y >= 3),
    then reconstructs individual class probabilities while respecting class order.
    """

    def __init__(self, base_estimator) -> None:
        self.base_estimator = base_estimator

    def fit(self, X, y, sample_weight=None) -> OrdinalClassifier:
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1, 2, 3])
        self.estimators_ = []

        # Trains 3 cumulative threshold classifiers: k in {1, 2, 3}
        for threshold in [1, 2, 3]:
            y_bin = (y_arr >= threshold).astype(int)
            clf = clone(self.base_estimator)
            if sample_weight is not None:
                clf.fit(X, y_bin, sample_weight=sample_weight)
            else:
                clf.fit(X, y_bin)
            self.estimators_.append(clf)

        return self

    def predict_proba(self, X) -> np.ndarray:
        n_samples = len(X)
        # q[:, 0] = P(Y >= 1), q[:, 1] = P(Y >= 2), q[:, 2] = P(Y >= 3)
        q = np.zeros((n_samples, 3), dtype=float)

        for idx, clf in enumerate(self.estimators_):
            probs_bin = clf.predict_proba(X)
            # Extract probability of binary class 1 (i.e., Y >= threshold)
            if 1 in clf.classes_:
                pos_col = list(clf.classes_).index(1)
                q[:, idx] = probs_bin[:, pos_col]
            else:
                q[:, idx] = 0.0

        # Reconstruct individual class probabilities:
        # P(0) = 1 - P(Y>=1)
        # P(1) = P(Y>=1) - P(Y>=2)
        # P(2) = P(Y>=2) - P(Y>=3)
        # P(3) = P(Y>=3)
        probs = np.zeros((n_samples, 4), dtype=float)
        probs[:, 0] = 1.0 - q[:, 0]
        probs[:, 1] = q[:, 0] - q[:, 1]
        probs[:, 2] = q[:, 1] - q[:, 2]
        probs[:, 3] = q[:, 2]

        # Clip small negative differences (when q_k > q_{k-1}) and renormalize rows to sum to 1
        probs = np.clip(probs, 0.0, 1.0)
        row_sums = probs.sum(axis=1, keepdims=True)
        # Fallback to uniform if a row sums to zero
        probs = np.where(row_sums > 0, probs / np.maximum(row_sums, 1e-12), 0.25)
        return probs

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)