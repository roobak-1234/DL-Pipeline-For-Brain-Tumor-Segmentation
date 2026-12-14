"""
Stage 3 — Risk Prediction (Inference - Optimized)
=================================================
Loads trained Random Survival Forest with in-memory caching and predicts:
  - Risk score (higher = worse prognosis)
  - Survival probability at config-defined time horizon (default 365 days)
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# Global in-memory cache for Risk model checkpoint
_RISK_MODEL_CACHE: Dict[str, Any] = {}


def _load_config(config_path: str = "config/Config.yaml") -> dict:
    if not Path(config_path).exists():
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _load_risk_checkpoint(config_path: str = "config/Config.yaml", force_reload: bool = False) -> dict:
    """Load risk checkpoint with in-memory caching."""
    global _RISK_MODEL_CACHE
    cfg = _load_config(config_path)
    ckpt_path = Path(cfg["paths"]["models"]["risk_model"])

    cache_key = str(ckpt_path)
    if not force_reload and cache_key in _RISK_MODEL_CACHE:
        return _RISK_MODEL_CACHE[cache_key]

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Risk model checkpoint not found: {ckpt_path}. Run train_risk_model.py first.")

    with open(ckpt_path, "rb") as f:
        bundle = pickle.load(f)

    _RISK_MODEL_CACHE[cache_key] = bundle
    return bundle


def predict_risk(
    age: float,
    grade: str,
    config_path: str = "config/Config.yaml",
) -> Tuple[float, float]:
    """
    Predict risk score and 1-year survival probability using cached model.
    """
    cfg = _load_config(config_path)
    bundle = _load_risk_checkpoint(config_path)

    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    time_horizon = cfg["risk_prediction"]["time_horizon_days"]

    grade_gbm = 1 if str(grade).upper() in ("GBM", "HGG") else 0
    feature_map = {"age": float(age), "grade_gbm": float(grade_gbm)}
    X = np.array([[feature_map.get(c, 0.0) for c in feature_cols]])

    # Raw ensemble hazard score from Random Survival Forest
    raw_risk = float(model.predict(X)[0])

    # Standardize raw cumulative hazard score (training cohort range ~48.0 to ~1750.0) into a bounded 0-100 scale
    MIN_RAW_RISK = 48.0
    MAX_RAW_RISK = 1750.0
    risk_score_100 = np.clip((raw_risk - MIN_RAW_RISK) / (MAX_RAW_RISK - MIN_RAW_RISK) * 100.0, 0.0, 100.0)
    risk_score = round(float(risk_score_100), 1)

    surv_fn = model.predict_survival_function(X, return_array=False)[0]
    times = surv_fn.x
    probs = surv_fn.y
    if time_horizon <= times[-1]:
        idx = np.searchsorted(times, time_horizon)
        survival_prob = float(probs[min(idx, len(probs) - 1)])
    else:
        survival_prob = float(probs[-1])

    logger.info(
        "Risk prediction: age=%.1f grade=%s -> raw_risk=%.2f standardized_risk_score=%.1f/100 P(surv>%dd)=%.3f",
        age,
        grade,
        raw_risk,
        risk_score,
        time_horizon,
        survival_prob,
    )
    return risk_score, survival_prob
