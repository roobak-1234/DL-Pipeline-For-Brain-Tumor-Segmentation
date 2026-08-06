"""
NeuroPriority — End-to-End Pipeline Orchestrator (Stages 1–3 + Report)
=======================================================================
Takes raw NIfTI scan paths and patient metadata, runs:
  Stage 1: MONAI SegResNet 3D segmentation
  Stage 2: PyRadiomics feature extraction + XGBoost grade prediction
  Stage 3: Random Survival Forest risk/survival prediction

Then generates a clinical Markdown report via Jinja2.

scan_paths keys must be: 't1', 't1c', 't2', 'flair'
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Dict

# Temp files go in the project's own tmp/ folder (relative to this file)
# Works regardless of what the root folder is named
_TMP_DIR = Path(__file__).parent.parent / "tmp"
_TMP_DIR.mkdir(parents=True, exist_ok=True)

import nibabel as nib
import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def _is_numeric_val(v) -> bool:
    """Check if a value is numeric and not NaN."""
    try:
        f = float(v)
        return not (f != f)  # NaN check
    except (TypeError, ValueError):
        return False


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_pipeline(
    scan_paths: Dict[str, str],
    patient_id: str,
    patient_age: float = 55.0,
    config_path: str = "config/config.yaml",
    output_dir: str = "reports",
    skip_explainability: bool = True,
) -> Path:
    """
    Run the NeuroPriority pipeline for one patient.

    Parameters
    ----------
    scan_paths : dict  {'t1': path, 't1c': path, 't2': path, 'flair': path}
    patient_id : str
    patient_age : float   patient age in years (used by risk model)
    config_path : str
    output_dir : str
    skip_explainability : bool  skip SHAP (much faster for demo)

    Returns
    -------
    report_path : Path to the generated Markdown report
    """
    cfg = _load_config(config_path)
    logger.info("=" * 60)
    logger.info("NeuroPriority Pipeline — Patient: %s", patient_id)
    logger.info("=" * 60)

    # ── Stage 1 — Segmentation ────────────────────────────────────────────────
    from src.utils_device import get_device
    device = get_device(config_path)
    logger.info("[Stage 1] Loading SegResNet model onto %s...", device)
    from src.stage1_segmentation.load_pretrained import load_monai_bundle
    from src.stage1_segmentation.inference import run_inference
    from src.stage1_segmentation.uncertainty import mc_dropout_uncertainty
    import torch

    model = load_monai_bundle(config_path)

    # run_inference uses nibabel internally — no MONAI transforms needed
    mask, seg_meta = run_inference(model, scan_paths, config_path)
    counts_dict = seg_meta.get("class_voxel_counts", {})
    logger.info("[Stage 1] Segmentation complete. Unique labels: %s", list(counts_dict.keys()))

    # MC Dropout uncertainty — run on a small dummy image for speed on the active device
    dummy_img = torch.randn(1, 4, 16, 16, 16, device=device)
    _, entropy_map = mc_dropout_uncertainty(model, dummy_img, config_path)
    uncertainty = float(np.mean(entropy_map))
    logger.info("[Stage 1] Uncertainty=%.4f", uncertainty)

    # Load reference image early — needed for affine/mask operations later
    t1c_key = "t1c" if "t1c" in scan_paths else "t1ce"
    ref_img = nib.load(scan_paths[t1c_key])

    # ── Stage 2a — Feature Extraction ─────────────────────────────────────────
    # STRATEGY: Use pre-computed features from CSV first (fast, no OOM risk).
    # Only fall back to live PyRadiomics if patient is not in the CSV.
    logger.info("[Stage 2] Looking up radiomic features for patient '%s'...", patient_id)

    features_csv = Path(cfg["paths"]["processed"]["radiomic_features"])
    features = None

    if features_csv.exists():
        try:
            df_features = pd.read_csv(features_csv)
            matches = df_features[df_features["patient_id"] == patient_id]
            if not matches.empty:
                features = matches.iloc[0].drop(["patient_id"]).to_dict()
                # Filter: keep only numeric values (drops 'grade'='GBM', NaN cols, etc.)
                features = {k: v for k, v in features.items() if _is_numeric_val(v)}
                logger.info("[Stage 2] Found %d pre-computed features in CSV.", len(features))
        except Exception as err:
            logger.warning("[Stage 2] Failed to read pre-computed CSV: %s. Falling back to live extraction.", err)

    if features is None:
        # Fallback: live extraction using downsampled image+mask (lightweight only)
        logger.info("[Stage 2] Patient not in CSV — running lightweight live extraction...")
        from src.stage2_feature_extraction.extract_radiomics import extract_features_lightweight
        mask_img = nib.Nifti1Image(mask.astype(np.uint8), ref_img.affine)
        with tempfile.NamedTemporaryFile(
            suffix=".nii.gz", delete=False, dir=str(_TMP_DIR)
        ) as tmp:
            mask_tmp_path = tmp.name
        nib.save(mask_img, mask_tmp_path)
        features = extract_features_lightweight(
            image_path=scan_paths[t1c_key],
            mask_path=mask_tmp_path,
            patient_id=patient_id,
            config_path=config_path,
        )

    logger.info("[Stage 2] %d features ready.", len(features))

    # ── Stage 2b — Grade Prediction ───────────────────────────────────────────
    logger.info("[Stage 2] Predicting tumor grade...")
    from src.stage3_grade_prediction.predict_grade import predict_grade
    grade, gbm_prob = predict_grade(features, config_path)
    logger.info("[Stage 2] Grade=%s  P(GBM)=%.3f", grade, gbm_prob)

    # ── Stage 3 — Risk Prediction ─────────────────────────────────────────────
    logger.info("[Stage 3] Predicting survival risk...")
    from src.stage4_risk_prediction.predict_risk import predict_risk
    risk_score, survival_prob = predict_risk(
        age=patient_age,
        grade=grade,
        config_path=config_path,
    )
    logger.info("[Stage 3] RiskScore=%.3f  SurvivalP1yr=%.3f", risk_score, survival_prob)

    # ── Stage 4 — Priority Score (DISABLED / COMMENTED OUT) ─────────────────
    # Connections to Stage 4 (Priority Scoring & Brain Atlas Lookup) are commented out
    # per project instructions to focus output on Stages 1, 2, and 3 only.
    #
    # logger.info("[Stage 4] Computing priority score...")
    # from src.stage5_priority_score.brain_atlas import mask_to_mni_centroid, lookup_atlas_region
    # from src.stage5_priority_score.priority_rules import compute_priority_score
    # affine = ref_img.affine
    # centroid_mm = mask_to_mni_centroid(mask, affine)
    # location, _ = lookup_atlas_region(centroid_mm, config_path)
    # priority_result = compute_priority_score(grade, risk_score, location, uncertainty, config_path)
    priority_result = None

    # ── Stage 5 — Explainability (DISABLED / COMMENTED OUT) ──────────────────
    # Connections to Stage 5 (SHAP / Grad-CAM Explainability) are commented out
    # per project instructions to focus output on Stages 1, 2, and 3 only.
    shap_grade, shap_risk = {}, {}
    # if not skip_explainability:
    #     logger.info("[Stage 5] Computing SHAP explanations...")
    #     from src.stage6_explainability.shap_explain import (
    #         explain_grade_prediction,
    #         explain_risk_prediction,
    #     )
    #     shap_grade = explain_grade_prediction(features, config_path)
    #     shap_risk = explain_risk_prediction(features, config_path)

    # ── Stage 6 — Report Generation (Stages 1–3 Outputs) ──────────────────────
    logger.info("[Stage 6] Generating clinical report for Stages 1, 2, and 3...")
    from src.stage7_report.generate_report import generate_report
    report_path = generate_report(
        patient_id=patient_id,
        grade=grade,
        gbm_probability=gbm_prob,
        risk_score=risk_score,
        survival_prob=survival_prob,
        priority_result=priority_result,
        shap_grade=shap_grade,
        shap_risk=shap_risk,
        uncertainty=uncertainty,
        config_path=config_path,
        output_dir=output_dir,
    )

    logger.info("[Pipeline] Complete (Stages 1–3). Report -> %s", report_path)
    return report_path
