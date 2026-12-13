from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from utils import apply_blend, build_feature_sets


def load_model(model_path: str | Path) -> Any:
    """Load and return the submitted fitted model artifact."""
    with Path(model_path).open("rb") as handle:
        return pickle.load(handle)


def predict(model: Any, day_and_lag_features_df: pd.DataFrame) -> np.ndarray:
    X_lr, _, _, X_hgb, _ = build_feature_sets(
        day_and_lag_features_df,
        model["season_map"],
        model["cluster_map"],
        model["inter_map"],
        model["target_prior"],
    )
    X_lr_mat = np.hstack([
        model["lr_scaler"].transform(X_lr[model["lr_num_cols"]]),
        X_lr[model["lr_binary_cols"]].values,
    ])
    X_hgb_df = X_hgb[model["hgb_cols"]]

    p_lr = model["lr_model"].predict_proba(X_lr_mat)[:, 1]
    p_hgb = model["hgb_model"].predict_proba(X_hgb_df)[:, 1]
    probs = apply_blend(p_lr, p_hgb, model["w_lr"], model.get("blend_mode", "raw"))

    return np.asarray(probs, dtype=float).reshape(-1)