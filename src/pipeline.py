"""
NeuroScan — End-to-End Optimized Pipeline Orchestrator (Stages 1–3 + Report)
============================================================================
Runs the deep learning + ML pipeline for brain tumor MRI scans:
  Stage 1: PyTorch inference_mode 3D MONAI SegResNet segmentation
  Stage 2: Radiomic feature lookup/extraction + XGBoost grade prediction
  Stage 3: Random Survival Forest risk/survival prediction
  Stage 6: Clinical Markdown report generation via Jinja2

Optimized with in-memory model caching, PyTorch inference_mode, and automatic RAM garbage collection.
"""
from __future__ import annotations

import gc
import logging
import os
import tempfile
from pathlib import Path
from typing import Dict

import nibabel as nib
import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

_TMP_DIR = Path(__file__).parent.parent / "tmp"
_TMP_DIR.mkdir(parents=True, exist_ok=True)

# In-memory feature cache for fast patient radiomics lookup
_FEATURE_CSV_CACHE: Dict[str, pd.DataFrame] = {}


def _is_numeric_val(v) -> bool:
    try:
        f = float(v)
        return not (f != f)
    except (TypeError, ValueError):
        return False


def _load_config(config_path: str = "config/config.yaml") -> dict:
    if not Path(config_path).exists():
        config_path = "config/Config.yaml"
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
    Run the optimized NeuroScan pipeline for one patient.
    """
    global _FEATURE_CSV_CACHE
    cfg = _load_config(config_path)

    logger.info("=" * 60)
    logger.info("NeuroScan Pipeline (Optimized) — Patient: %s", patient_id)
    logger.info("=" * 60)

    # ── Stage 1 — Segmentation ────────────────────────────────────────────────
    from src.utils_device import get_device
    device = get_device(config_path)
    logger.info("[Stage 1] Loading SegResNet model (cached)...")
    from src.stage1_segmentation.load_pretrained import load_monai_bundle
    from src.stage1_segmentation.inference import run_inference

    model = load_monai_bundle(config_path)
    mask, seg_meta = run_inference(model, scan_paths, config_path)
    counts_dict = seg_meta.get("class_voxel_counts", {})
    logger.info("[Stage 1] Segmentation complete. Unique labels: %s", list(counts_dict.keys()))

    uncertainty = 0.0
    t1c_key = "t1c" if "t1c" in scan_paths else "t1ce"
    ref_img = nib.load(scan_paths[t1c_key])
    ref_affine = getattr(ref_img, "affine", np.eye(4)).copy()
    mri_vol = np.asarray(ref_img.dataobj, dtype=np.float32)
    del ref_img
    gc.collect()

    # Save 3D NIfTI segmentation mask to dedicated folder
    from src.stage1_segmentation.export_mask import save_segmentation_nifti

    masks_dir_setting = cfg.get("paths", {}).get("masks_output", "segmented_masks")
    masks_dir = Path(masks_dir_setting)
    masks_dir.mkdir(parents=True, exist_ok=True)
    mask_nifti_path = masks_dir / f"mask_{patient_id}.nii.gz"
    save_segmentation_nifti(mask, scan_paths[t1c_key], mask_nifti_path)

    # ── Stage 2a — Feature Extraction (Cached Lookup) ────────────────────────
    features_csv = Path(cfg["paths"]["processed"]["radiomic_features"])
    features = None

    if features_csv.exists():
        try:
            cache_key = str(features_csv)
            if cache_key not in _FEATURE_CSV_CACHE:
                _FEATURE_CSV_CACHE[cache_key] = pd.read_csv(features_csv)
            
            df_features = _FEATURE_CSV_CACHE[cache_key]
            matches = df_features[df_features["patient_id"] == patient_id]
            if not matches.empty:
                features = matches.iloc[0].drop(["patient_id"]).to_dict()
                features = {k: v for k, v in features.items() if _is_numeric_val(v)}
                logger.info("[Stage 2] Found %d pre-computed features in cached CSV.", len(features))
        except Exception as err:
            logger.warning("[Stage 2] Failed to read pre-computed CSV: %s. Falling back to live extraction.", err)

    if features is None:
        logger.info("[Stage 2] Patient not in CSV — running lightweight live extraction...")
        from src.stage2_feature_extraction.extract_radiomics import extract_features_lightweight
        
        # Ensure mask is binary tumor mask (1=tumor, 0=background) matching ref_img shape
        mask_binary = (mask > 0).astype(np.uint8)
        if np.count_nonzero(mask_binary) == 0:
            logger.warning("[Stage 2] Segmented mask contains 0 tumor voxels. Using default baseline features.")
            features = {"original_shape_MeshVolume": 0.0, "original_shape_SurfaceArea": 0.0}
        else:
            mask_img = nib.Nifti1Image(mask_binary, ref_affine)
            with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False, dir=str(_TMP_DIR)) as tmp:
                mask_tmp_path = tmp.name
            nib.save(mask_img, mask_tmp_path)
            del mask_img
            gc.collect()
            try:
                features = extract_features_lightweight(
                    image_path=scan_paths[t1c_key],
                    mask_path=mask_tmp_path,
                    patient_id=patient_id,
                    config_path=config_path,
                )
            finally:
                try:
                    if os.path.exists(str(mask_tmp_path)):
                        os.remove(mask_tmp_path)
                except Exception:
                    pass

    # ── Stage 2b — Grade Prediction (Cached Checkpoint) ──────────────────────
    from src.stage3_grade_prediction.predict_grade import predict_grade
    grade, gbm_prob = predict_grade(features, config_path)
    logger.info("[Stage 2] Grade=%s | P(GBM)=%.3f", grade, gbm_prob)

    # ── Stage 3 — Risk Prediction (Cached Checkpoint) ────────────────────────
    from src.stage4_risk_prediction.predict_risk import predict_risk
    risk_score, survival_prob = predict_risk(
        age=patient_age,
        grade=grade,
        config_path=config_path,
    )
    logger.info("[Stage 3] RiskScore=%.3f | SurvivalP1yr=%.3f", risk_score, survival_prob)

    priority_result = None
    shap_grade, shap_risk = {}, {}

    # ── Stage 6 — Report Generation ───────────────────────────────────────────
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

    gc.collect()
    logger.info("[Pipeline] Complete. Clinical Report -> %s", report_path)
    return report_path
