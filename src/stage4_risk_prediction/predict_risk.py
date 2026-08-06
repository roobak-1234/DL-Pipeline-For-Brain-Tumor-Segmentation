"""
Stage 3 — Risk Prediction (Inference)
=======================================
Loads the trained Random Survival Forest and predicts:
  - Risk score (higher = worse prognosis)
  - Survival probability at config-defined time horizon (default 365 days)
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def predict_risk(
    age: float,
    grade: str,
    config_path: str = "config/config.yaml",
) -> Tuple[float, float]:
    """
    Predict risk score and 1-year survival probability for one patient.

    Parameters
    ----------
    age    : float  - patient age in years
    grade  : str    - 'GBM' or 'LGG' (or 'HGG'/'LGG')
    config_path : str

    Returns
    -------
    risk_score    : float - cumulative hazard-based risk (higher = worse)
    survival_prob : float - P(survival > time_horizon_days)
    """
    cfg = _load_config(config_path)
    ckpt_path    = Path(cfg["paths"]["models"]["risk_model"])
    time_horizon = cfg["risk_prediction"]["time_horizon_days"]

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Risk model not found: {ckpt_path}. Run train_risk_model.py first."
        )

    with open(ckpt_path, "rb") as f:
        bundle = pickle.load(f)

    model        = bundle["model"]
    feature_cols = bundle["feature_cols"]   # ["age", "grade_gbm"]

    # Encode grade: GBM/HGG -> 1, LGG -> 0
    grade_gbm = 1 if str(grade).upper() in ("GBM", "HGG") else 0

    feature_map = {"age": float(age), "grade_gbm": float(grade_gbm)}
    X = np.array([[feature_map.get(c, 0.0) for c in feature_cols]])

    risk_score = float(model.predict(X)[0])

    # Survival function at specified time horizon
    surv_fn = model.predict_survival_function(X, return_array=False)[0]
    times = surv_fn.x
    probs = surv_fn.y
    if time_horizon <= times[-1]:
        idx = np.searchsorted(times, time_horizon)
        survival_prob = float(probs[min(idx, len(probs) - 1)])
    else:
        survival_prob = float(probs[-1])

    logger.info(
        "Risk prediction: age=%.1f grade=%s -> risk_score=%.3f P(surv>%dd)=%.3f",
        age, grade, risk_score, time_horizon, survival_prob,
    )
    return risk_score, survival_prob
