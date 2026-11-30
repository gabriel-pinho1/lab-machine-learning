#def load_model(model_path):
"""Return␣the␣fitted␣predictor␣and␣plain␣numerical␣state."""
#def predict(model,day_and_lag_features_df):
"""Return␣a␣finite␣NumPy␣array␣with␣shape␣(1,)."""

from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any
import numpy as np
import pandas as pd

from utils import month_sine, trimester_sine, apply_blend, build_feature_sets


def load_model(model_path: str | Path) -> Any:
    """Load and return the submitted fitted model artifact."""
    with Path(model_path).open("rb") as handle:
        return pickle.load(handle)


def predict(model: Any,  day_and_lag_features_df: pd.DataFrame) -> np.ndarray:
    X_lr, _, _, X_hgb, _ = build_feature_sets(day_and_lag_features_df)
    X_lr_mat = np.hstack([
        model["lr_scaler"].transform(X_lr[model["lr_num_cols"]]),
        X_lr[model["lr_binary_cols"]].values,
    ])
    X_hgb_df = X_hgb[model["hgb_cols"]]

    p_lr = model["lr_model"].predict_proba(X_lr_mat)[:, 1]
    p_hgb = model["hgb_model"].predict_proba(X_hgb_df)[:, 1]
    probs = apply_blend(p_lr, p_hgb, model["w_lr"], model.get("blend_mode", "power"))
    
    return np.asarray(probs, dtype=float).reshape(-1)
