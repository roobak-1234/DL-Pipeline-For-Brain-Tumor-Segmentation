"""
Stage 6 — SHAP Explainability for XGBoost Models
==================================================
Computes SHAP values for the grade (Stage 3) and risk (Stage 4)
XGBoost/tree-based models and returns a summary dict for report use.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import shap
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def explain_grade_prediction(
    features: dict | pd.Series,
    config_path: str = "config/config.yaml",
    top_n: int = 10,
) -> Dict[str, float]:
    """
    Return top-N SHAP feature contributions for the grade XGBoost model.

    Parameters
    ----------
    features : dict or pd.Series
    top_n    : number of top contributing features to return

    Returns
    -------
    shap_contributions : {feature_name: shap_value}  sorted by |shap| desc
    """
    cfg = _load_config(config_path)
    ckpt_path = Path(cfg["paths"]["models"]["grade_model"])
    background_n = cfg["explainability"]["shap_background_samples"]

    with open(ckpt_path, "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    if isinstance(features, dict):
        X = pd.DataFrame([{c: features.get(c, 0.0) for c in feature_cols}])
    else:
        X = features[feature_cols].to_frame().T

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)           # shape (1, n_features) or list

    # For binary classification shap_values may be a list [class0, class1]
    if isinstance(shap_values, list):
        sv = shap_values[1][0]                       # GBM class
    else:
        sv = shap_values[0]

    contributions = dict(zip(feature_cols, sv.tolist()))
    top = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]
    logger.info("Top SHAP features for grade: %s", top[:3])
    return dict(top)


def explain_risk_prediction(
    features: dict | pd.Series,
    config_path: str = "config/config.yaml",
    top_n: int = 10,
) -> Dict[str, float]:
    """
    Return top-N SHAP feature contributions for the risk RSF model.

    Note: scikit-survival's RSF is not natively supported by shap.TreeExplainer.
    We wrap it as a callable returning cumulative hazard predictions.
    """
    cfg = _load_config(config_path)
    ckpt_path = Path(cfg["paths"]["models"]["risk_model"])

    with open(ckpt_path, "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    if isinstance(features, dict):
        X = pd.DataFrame([{c: features.get(c, 0.0) for c in feature_cols}])
    else:
        X = features[feature_cols].to_frame().T

    # Use KernelExplainer as RSF is not tree-explain-compatible via standard API
    background = shap.maskers.Independent(X, max_samples=50)
    explainer = shap.KernelExplainer(model.predict, background)
    shap_values = explainer.shap_values(X, nsamples=100, silent=True)

    contributions = dict(zip(feature_cols, shap_values[0].tolist()))
    top = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]
    logger.info("Top SHAP features for risk: %s", top[:3])
    return dict(top)
