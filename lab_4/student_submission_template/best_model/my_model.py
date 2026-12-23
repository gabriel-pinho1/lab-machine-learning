from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from utilities import (
    apply_medians,
    apply_multipliers,
    engineer_features,
    get_seasons,
    predict_proba_aligned,
)


def load_model(model_path: str | Path) -> Any:
    """Return the fitted predictor and plain numerical state."""
    with Path(model_path).open("rb") as handle:
        return pickle.load(handle)


def predict(model: Any, day_and_lag_features_df: pd.DataFrame) -> np.ndarray:
    """Return a finite NumPy array with shape (1,)."""
    use_bio = bool(model.get("use_bio", False))
    feature_columns = list(model["feature_columns"])

    seasons = get_seasons(day_and_lag_features_df["Date"])
    X = engineer_features(day_and_lag_features_df, use_bio=use_bio)
    X = X.reindex(columns=feature_columns)
    X_arr = apply_medians(X, seasons, model["medians"])

    probs = predict_proba_aligned(model["model"], X_arr)
    multipliers = model.get("class_multipliers", np.ones(probs.shape[1], dtype=float))
    preds = apply_multipliers(probs, multipliers)

    return np.asarray(preds, dtype=int).reshape(-1)