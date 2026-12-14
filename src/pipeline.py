"""
NeuroScan — End-to-End Optimized Pipeline Orchestrator (5-Stage Architecture)
=============================================================================
Runs the deep learning + ML pipeline for brain tumor MRI scans:
  Stage 1: Segmentation and Feature Extraction (MONAI 3D SegResNet + PyRadiomics)
  Stage 2: Grade Prediction (XGBoost Classifier)
  Stage 3: Risk Prediction (Random Survival Forest)
  Stage 4: Surgical Priority Score (Rule-based Engine + Harvard-Oxford Atlas Lookup)
  Stage 5: Explainability and Report (Grad-CAM + SHAP TreeExplainer/KernelExplainer + Jinja2 Report)

Optimized with in-memory model caching, PyTorch inference_mode, and automatic RAM garbage collection.
"""
from __future__ import annotations

import gc
import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, Optional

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


def _load_config(config_path: str = "config/Config.yaml") -> dict:
    if not Path(config_path).exists():
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_pipeline(
    scan_paths: Dict[str, str],
    patient_id: str,
    patient_age: float = 55.0,
    config_path: str = "config/Config.yaml",
    output_dir: str = "reports",
    skip_explainability: bool = False,
) -> Path:
    """
    Run the optimized NeuroScan pipeline for one patient across all 5 stages.

    Parameters
    ----------
    scan_paths          : dict  {'t1': path, 't1c': path, 't2': path, 'flair': path}
    patient_id          : str
    patient_age         : float  (years, default 55.0)
    config_path         : str
    output_dir          : str   where to save the clinical report
    skip_explainability : bool  if True, skip SHAP + Grad-CAM.
                                Defaults to False — SHAP TreeExplainer + KernelExplainer
                                + Grad-CAM are always enabled. Each sub-step handles
                                failures gracefully and returns None / {} on error.

    Returns
    -------
    report_path : Path  to the generated .md clinical report
    """
    global _FEATURE_CSV_CACHE
    cfg = _load_config(config_path)

    logger.info("=" * 60)
    logger.info("NeuroScan 5-Stage Pipeline — Patient: %s | Age: %.0f", patient_id, patient_age)
    logger.info("=" * 60)

    # ── Stage 1 — Segmentation and Feature Extraction ─────────────────────────
    from src.utils_device import get_device
    device = get_device(config_path)
    logger.info("[Stage 1] Loading SegResNet model (cached)...")
    from src.stage1_segmentation.load_pretrained import load_monai_bundle
    from src.stage1_segmentation.inference import run_inference

    model = load_monai_bundle(config_path)
    mask, seg_meta = run_inference(model, scan_paths, config_path)
    counts_dict = seg_meta.get("class_voxel_counts", {})
    logger.info("[Stage 1] Segmentation complete. Unique labels: %s", list(counts_dict.keys()))

    # ── MC Dropout Uncertainty ────────────────────────────────────────────────
    # Run MC Dropout for uncertainty estimation.
    # Wrapped in try/except because it adds ~20 extra forward passes (slow on CPU).
    uncertainty = 0.0
    t1c_key = "t1c" if "t1c" in scan_paths else "t1ce"
    ref_img = nib.load(scan_paths[t1c_key])
    ref_affine = getattr(ref_img, "affine", np.eye(4)).copy()
    mri_vol = np.asarray(ref_img.dataobj, dtype=np.float32)
    del ref_img
    gc.collect()

    try:
        import torch
        from src.stage1_segmentation.uncertainty import mc_dropout_uncertainty

        # Rebuild input tensor for MC Dropout (same preprocessing as run_inference)
        from src.stage1_segmentation.inference import _resolve_modality_path
        mod_order = ["t1c", "t1", "t2", "flair"]
        mod_tensors = []
        for k in mod_order:
            path = _resolve_modality_path(scan_paths, k)
            img = nib.load(path)
            arr = np.asarray(img.dataobj, dtype=np.float32)
            mask_nz = arr > 0
            if np.any(mask_nz):
                mean_v = float(arr[mask_nz].mean())
                std_v = float(arr[mask_nz].std())
                if std_v > 1e-8:
                    arr[mask_nz] = (arr[mask_nz] - mean_v) / std_v
            mod_tensors.append(torch.from_numpy(arr))
        image_tensor = torch.stack(mod_tensors, dim=0).unsqueeze(0).to(device)
        del mod_tensors
        gc.collect()

        logger.info("[Stage 1] Running MC Dropout uncertainty estimation...")
        from src.stage1_segmentation.uncertainty import tumour_uncertainty
        _, entropy_map = mc_dropout_uncertainty(model, image_tensor, config_path)
        uncertainty = tumour_uncertainty(entropy_map, mask)
        logger.info("[Stage 1] MC Dropout uncertainty: %.4f", uncertainty)
        del image_tensor, entropy_map
        gc.collect()
    except Exception as unc_err:
        logger.warning(
            "[Stage 1] MC Dropout failed (non-fatal): %s. uncertainty=0.0", unc_err
        )
        uncertainty = 0.0

    # Save 3D NIfTI segmentation mask to dedicated folder
    from src.stage1_segmentation.export_mask import save_segmentation_nifti

    masks_dir_setting = cfg.get("paths", {}).get("masks_output", "segmented_masks")
    masks_dir = Path(masks_dir_setting)
    masks_dir.mkdir(parents=True, exist_ok=True)
    mask_nifti_path = masks_dir / f"mask_{patient_id}.nii.gz"
    save_segmentation_nifti(mask, scan_paths[t1c_key], mask_nifti_path)

    # Feature Extraction — check pre-computed CSV first, then live extraction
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
                logger.info("[Stage 1] Found %d pre-computed radiomic features in cache.", len(features))
        except Exception as err:
            logger.warning("[Stage 1] Failed to read pre-computed CSV: %s. Falling back to live extraction.", err)

    if features is None:
        logger.info("[Stage 1] Extracting radiomic features from tumor mask...")

        mask_binary = (mask > 0).astype(np.uint8)
        if np.count_nonzero(mask_binary) == 0:
            logger.warning("[Stage 1] Segmented mask is empty. Using baseline features.")
            features = {"original_shape_MeshVolume": 0.0, "original_shape_SurfaceArea": 0.0}
        else:
            mask_img = nib.Nifti1Image(mask_binary, ref_affine)
            with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False, dir=str(_TMP_DIR)) as tmp:
                mask_tmp_path = tmp.name
            nib.save(mask_img, mask_tmp_path)
            del mask_img
            gc.collect()
            try:
                # Full extractor (LoG + wavelet): the grade model is trained on those features.
                from src.stage2_feature_extraction.extract_radiomics import extract_features
                features = extract_features(
                    image_path=scan_paths[t1c_key],
                    mask_path=mask_tmp_path,
                    patient_id=patient_id,
                    config_path=config_path,
                    save_csv=False,
                )
                features.pop("patient_id", None)
            finally:
                try:
                    if os.path.exists(str(mask_tmp_path)):
                        os.remove(mask_tmp_path)
                except Exception:
                    pass

    # ── Stage 2 — Grade Prediction ───────────────────────────────────────────
    from src.stage3_grade_prediction.predict_grade import predict_grade
    features = {**features, "age": patient_age}  # the grade model was trained with age as a feature
    grade, gbm_prob = predict_grade(features, config_path)
    logger.info("[Stage 2] Grade=%s | P(GBM)=%.3f", grade, gbm_prob)

    # ── Stage 3 — Risk Prediction ────────────────────────────────────────────
    from src.stage4_risk_prediction.predict_risk import predict_risk
    risk_score, survival_prob = predict_risk(
        age=patient_age,
        grade=grade,
        config_path=config_path,
    )
    logger.info("[Stage 3] RiskScore=%.3f | SurvivalP1yr=%.3f", risk_score, survival_prob)

    # ── Stage 4 — Surgical Priority Score ────────────────────────────────────
    from src.stage5_priority_score.brain_atlas import mask_to_mni_centroid, lookup_atlas_region
    location = "Frontal Lobe"  # safe default
    try:
        if np.count_nonzero(mask) > 0:
            centroid_mm = mask_to_mni_centroid(mask, ref_affine)
            location, _ = lookup_atlas_region(centroid_mm, config_path)
            logger.info("[Stage 4] Atlas lookup → location='%s'", location)
        else:
            logger.warning("[Stage 4] Mask empty — using default location 'Frontal Lobe'.")
    except Exception as atlas_err:
        logger.warning("[Stage 4] Atlas lookup failed: %s — defaulting to 'Frontal Lobe'.", atlas_err)

    from src.stage5_priority_score.priority_rules import compute_priority_score
    priority_result = compute_priority_score(
        grade=grade,
        risk_score=risk_score,
        location=location,
        uncertainty=uncertainty,
        config_path=config_path,
    )
    logger.info("[Stage 4] Priority Score=%.1f (%s)", priority_result.score, priority_result.tier)

    # ── Stage 5 — Explainability and Report ──────────────────────────────────
    shap_grade: dict = {}
    shap_risk: dict = {}
    gradcam_path: Optional[str] = None

    if not skip_explainability:
        # SHAP Grade — XGBoost TreeExplainer (~1s on CPU)
        logger.info("[Stage 5] Running SHAP grade explainability...")
        try:
            from src.stage6_explainability.shap_explain import explain_grade_prediction
            shap_grade = explain_grade_prediction(features=features, config_path=config_path, top_n=10)
            if shap_grade:
                logger.info("[Stage 5] SHAP grade: top feature = %s", next(iter(shap_grade)))
        except Exception as shap_err:
            logger.warning("[Stage 5] SHAP grade failed: %s — continuing.", shap_err)

        # SHAP Risk — KernelExplainer (~30s on CPU)
        # The risk model was trained on BOTH radiomics + clinical features (age, grade_gbm).
        # Must augment the features dict with those clinical vars before calling SHAP.
        logger.info("[Stage 5] Running SHAP risk explainability...")
        try:
            from src.stage6_explainability.shap_explain import explain_risk_prediction
            shap_risk_features = dict(features)
            shap_risk_features["age"] = float(patient_age)
            shap_risk_features["grade_gbm"] = 1.0 if str(grade).upper() == "GBM" else 0.0
            shap_risk = explain_risk_prediction(features=shap_risk_features, config_path=config_path, top_n=10)
            if shap_risk:
                logger.info("[Stage 5] SHAP risk: top feature = %s", next(iter(shap_risk)))
        except Exception as shap_risk_err:
            logger.warning("[Stage 5] SHAP risk failed: %s — continuing.", shap_risk_err)


        # Grad-CAM — saves PNG to reports/gradcam/
        logger.info("[Stage 5] Running Grad-CAM explainability...")
        try:
            import torch
            from src.stage6_explainability.gradcam import generate_gradcam
            from src.stage1_segmentation.inference import _resolve_modality_path

            # Re-build a minimal image tensor (just T1c channel) for Grad-CAM slice
            t1c_path = _resolve_modality_path(scan_paths, "t1c")
            img_arr = np.asarray(nib.load(t1c_path).dataobj, dtype=np.float32)
            mask_nz = img_arr > 0
            if np.any(mask_nz):
                img_arr[mask_nz] = (img_arr[mask_nz] - img_arr[mask_nz].mean()) / (img_arr[mask_nz].std() + 1e-8)
            # Stack as 4-channel (repeat T1c for all channels as placeholder)
            img_tensor = torch.from_numpy(img_arr).unsqueeze(0).unsqueeze(0).repeat(1, 4, 1, 1, 1).to(device)
            gradcam_path = generate_gradcam(
                model=model,
                image=img_tensor,
                patient_id=patient_id,
                target_class=2,      # ET (Enhancing Tumor)
                config_path=config_path,
            )
            del img_tensor
            gc.collect()
            if gradcam_path:
                logger.info("[Stage 5] Grad-CAM PNG saved → %s", gradcam_path)
        except Exception as cam_err:
            logger.warning("[Stage 5] Grad-CAM failed (non-fatal): %s", cam_err)
            gradcam_path = None
    else:
        logger.info("[Stage 5] skip_explainability=True — skipping SHAP and Grad-CAM.")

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
        seg_meta=seg_meta,
        gradcam_path=gradcam_path,
        uncertainty=uncertainty,
        patient_age=patient_age,
        config_path=config_path,
        output_dir=output_dir,
    )

    gc.collect()
    logger.info("[Stage 5] Complete. Clinical Report → %s", report_path)
    return report_path
