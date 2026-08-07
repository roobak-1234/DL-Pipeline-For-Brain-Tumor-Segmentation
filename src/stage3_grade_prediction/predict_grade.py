"""
Stage 2 — Grade Prediction (Inference - Optimized)
==================================================
Loads trained XGBoost checkpoint with in-memory caching and predicts
tumor grade with probability for a patient's radiomic features.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# Global in-memory cache for Grade model checkpoint
_GRADE_MODEL_CACHE: Dict[str, Any] = {}


def _load_config(config_path: str = "config/config.yaml") -> dict:
    if not Path(config_path).exists():
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _load_grade_checkpoint(config_path: str = "config/config.yaml", force_reload: bool = False) -> dict:
    """Load grade checkpoint with in-memory caching."""
    global _GRADE_MODEL_CACHE
    cfg = _load_config(config_path)
    ckpt_path = Path(cfg["paths"]["models"]["grade_model"])

    cache_key = str(ckpt_path)
    if not force_reload and cache_key in _GRADE_MODEL_CACHE:
        return _GRADE_MODEL_CACHE[cache_key]

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Grade model checkpoint not found: {ckpt_path}. Run train_grade_model.py first.")

    with open(ckpt_path, "rb") as f:
        bundle = pickle.load(f)

    _GRADE_MODEL_CACHE[cache_key] = bundle
    return bundle


def predict_grade(
    features: dict | pd.Series,
    config_path: str = "config/config.yaml",
) -> Tuple[str, float]:
    """
    Predict tumor grade for one patient using cached model.
    """
    bundle = _load_grade_checkpoint(config_path)
    model = bundle["model"]
    le = bundle["label_encoder"]
    feature_cols = bundle["feature_cols"]

    if isinstance(features, dict):
        X = np.array([[features.get(c, 0.0) for c in feature_cols]])
    else:
        X = features[feature_cols].values.reshape(1, -1)

    proba = model.predict_proba(X)[0]
    pred_idx = int(np.argmax(proba))
    
    if hasattr(le, "inverse_transform"):
        grade = le.inverse_transform([pred_idx])[0]
        gbm_idx = list(le.classes_).index("GBM") if "GBM" in le.classes_ else 1
    else:
        grade = "GBM" if pred_idx == 1 else "LGG"
        gbm_idx = 1

    gbm_prob = float(proba[gbm_idx])
    logger.info("Grade prediction: %s (P(GBM)=%.3f)", grade, gbm_prob)
    return grade, gbm_prob
