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


def _load_config(config_path: str = "config/Config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)



def _safe_float(v) -> float:
    """Coerce a value to float, returning 0.0 on failure (handles strings like '[5E-1]')."""
    if isinstance(v, (int, float)):
        return float(v)
    try:
        s = str(v).strip().strip("[]").strip()
        return float(s)
    except (ValueError, TypeError):
        return 0.0


def explain_grade_prediction(
    features: dict | pd.Series,
    config_path: str = "config/Config.yaml",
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
    Returns empty dict on any failure so the pipeline does not crash.
    """
    try:
        cfg = _load_config(config_path)
        ckpt_path = Path(cfg["paths"]["models"]["grade_model"])

        if not ckpt_path.exists():
            logger.warning("Grade model checkpoint not found: %s — skipping SHAP.", ckpt_path)
            return {}

        with open(ckpt_path, "rb") as f:
            bundle = pickle.load(f)

        model = bundle["model"]
        feature_cols = bundle["feature_cols"]

        if isinstance(features, dict):
            X = pd.DataFrame([{c: _safe_float(features.get(c, 0.0)) for c in feature_cols}])
        else:
            X = features[feature_cols].to_frame().T.apply(pd.to_numeric, errors="coerce").fillna(0.0)

        # Note: SHAP _tree.py has been patched to strip '[...]' from XGBoost 3.x base_score.
        explainer = shap.TreeExplainer(model)

        shap_values = explainer.shap_values(X)  # shape (1, n_features) or list

        # Handle both SHAP API styles:
        #  - Old API (shap < 0.40): list of arrays [class0_array, class1_array]
        #  - New API (shap >= 0.40): single ndarray, shape (n_samples, n_features)
        #    or (n_samples, n_features, n_classes)
        if isinstance(shap_values, list):
            # Old API: binary classification returns [neg_class_shap, pos_class_shap]
            sv = np.asarray(shap_values[1])[0]  # GBM (positive) class, first sample
        elif isinstance(shap_values, np.ndarray):
            if shap_values.ndim == 3:
                # shape (n_samples, n_features, n_classes)
                sv = shap_values[0, :, 1]  # first sample, GBM class
            else:
                # shape (n_samples, n_features) — already the contribution for positive class
                sv = shap_values[0]
        else:
            # Unexpected type — try to coerce
            sv = np.asarray(shap_values).flatten()[:len(feature_cols)]

        # SHAP explains the model's class 1. The label encoder sorts classes (GBM=0, LGG=1), so flip the sign
        # to make positive values always mean "towards GBM", as the report states.
        classes = list(getattr(bundle.get("label_encoder"), "classes_", ["LGG", "GBM"]))
        if len(classes) == 2 and classes[1] != "GBM":
            sv = -np.asarray(sv)

        contributions = dict(zip(feature_cols, np.asarray(sv).tolist()))
        top = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]
        logger.info("Top SHAP features for grade: %s", top[:3])
        return dict(top)

    except Exception as exc:
        logger.warning("SHAP grade explanation failed: %s — returning empty dict.", exc)
        return {}


def explain_risk_prediction(
    features: dict | pd.Series,
    config_path: str = "config/Config.yaml",
    top_n: int = 10,
) -> Dict[str, float]:
    """
    Return top-N SHAP feature contributions for the risk RSF model.

    Note: scikit-survival's RSF is not natively supported by shap.TreeExplainer.
    We wrap it as a callable returning cumulative hazard predictions.

    This function is intentionally slow (KernelExplainer with nsamples=100).
    It is only called when skip_explainability=False.
    Returns empty dict on any failure so the pipeline does not crash.
    """
    try:
        cfg = _load_config(config_path)
        ckpt_path = Path(cfg["paths"]["models"]["risk_model"])

        if not ckpt_path.exists():
            logger.warning("Risk model checkpoint not found: %s — skipping SHAP.", ckpt_path)
            return {}

        with open(ckpt_path, "rb") as f:
            bundle = pickle.load(f)

        model = bundle["model"]
        feature_cols = bundle["feature_cols"]

        if isinstance(features, dict):
            X = pd.DataFrame([{c: _safe_float(features.get(c, 0.0)) for c in feature_cols}])
        else:
            X = features[feature_cols].to_frame().T.apply(pd.to_numeric, errors="coerce").fillna(0.0)

        # RSF.predict() returns a structured array with field 'mean' (cumulative hazard).
        # KernelExplainer needs a callable that returns a plain 1-D float array.
        def _rsf_predict(data: np.ndarray) -> np.ndarray:
            raw = model.predict(data)
            if hasattr(raw, "dtype") and raw.dtype.names:
                # Structured array — extract the last field (cumulative hazard mean)
                return raw[raw.dtype.names[-1]].astype(float)
            return np.asarray(raw, dtype=float)

        # Use a zero-vector as background baseline.
        # Using X itself as background makes all SHAP values = 0 (no difference to explain).
        # A zero vector represents the "absence of all features" — a neutral reference point.
        background = np.zeros((1, len(feature_cols)), dtype=np.float64)
        explainer = shap.KernelExplainer(_rsf_predict, background)
        shap_values = explainer.shap_values(X.values, nsamples=100, silent=True)

        sv = np.asarray(shap_values)
        if sv.ndim > 1:
            sv = sv[0]

        contributions = dict(zip(feature_cols, sv.tolist()))
        top = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]
        logger.info("Top SHAP features for risk: %s", top[:3])
        return dict(top)

    except Exception as exc:
        logger.warning("SHAP risk explanation failed: %s — returning empty dict.", exc)
        return {}

