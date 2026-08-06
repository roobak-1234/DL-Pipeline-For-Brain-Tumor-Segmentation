"""
Stage 3 — Grade Prediction (Inference)
=======================================
Loads the trained XGBoost checkpoint and returns a grade prediction
with probability for a single patient's radiomic feature vector.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def predict_grade(
    features: dict | pd.Series,
    config_path: str = "config/config.yaml",
) -> Tuple[str, float]:
    """
    Predict tumor grade for one patient.

    Parameters
    ----------
    features : dict or pd.Series of radiomic features (same columns as training)
    config_path : str

    Returns
    -------
    grade       : str   'LGG' or 'GBM'
    probability : float probability of GBM (class 1)
    """
    cfg = _load_config(config_path)
    ckpt_path = Path(cfg["paths"]["models"]["grade_model"])

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Grade model checkpoint not found: {ckpt_path}. "
            "Run train_grade_model.py first."
        )

    with open(ckpt_path, "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    le = bundle["label_encoder"]
    feature_cols = bundle["feature_cols"]

    # Align feature vector to training columns
    if isinstance(features, dict):
        X = np.array([[features.get(c, 0.0) for c in feature_cols]])
    else:
        X = features[feature_cols].values.reshape(1, -1)

    proba = model.predict_proba(X)[0]           # ordered by le.classes_
    pred_idx = int(np.argmax(proba))
    grade = le.inverse_transform([pred_idx])[0]

    # LabelEncoder sorts alphabetically: GBM=0, LGG=1
    # Always look up GBM index explicitly so it's robust to re-fitting
    gbm_idx = list(le.classes_).index("GBM")
    gbm_prob = float(proba[gbm_idx])

    logger.info("Grade prediction: %s  (P(GBM)=%.3f)", grade, gbm_prob)
    return grade, gbm_prob
