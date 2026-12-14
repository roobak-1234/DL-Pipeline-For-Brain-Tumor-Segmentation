"""
Stage 2 — Radiomic Feature Extraction
======================================
Wraps PyRadiomics to extract radiomic features from a NIfTI image
and its corresponding segmentation mask.

Output is one row of features written to data/processed/radiomic_features.csv.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yaml

# NOTE: 'from radiomics import featureextractor' is intentionally NOT imported here.
# It loads SimpleITK which requires ~200MB RAM. It is imported lazily inside
# extract_features() and extract_features_lightweight() only when called.

logger = logging.getLogger(__name__)
# Suppress noisy PyRadiomics logging by default
logging.getLogger("radiomics").setLevel(logging.WARNING)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def extract_features(
    image_path: str,
    mask_path: str,
    patient_id: str,
    config_path: str = "config/config.yaml",
    append: bool = True,
    save_csv: bool = True,
) -> Dict[str, float]:
    """
    Extract radiomic features for a single patient scan.

    Parameters
    ----------
    image_path  : str  — path to the reference NIfTI image (e.g., T1ce)
    mask_path   : str  — path to the binary/label NIfTI mask
    patient_id  : str  — identifier written to the output CSV
    config_path : str
    append      : bool — if True, append row to existing CSV; else overwrite
    save_csv    : bool — False for app inference, so new patients never enter the training CSV

    Returns
    -------
    features : dict  {feature_name: value}
    """
    cfg = _load_config(config_path)
    params_file = cfg["radiomics"]["params_file"]
    output_csv = Path(cfg["paths"]["processed"]["radiomic_features"])
    label = cfg["radiomics"]["label_value"]

    logger.info("Extracting radiomic features for patient '%s'", patient_id)

    from radiomics import featureextractor  # lazy import — avoids DLL load at startup
    extractor = featureextractor.RadiomicsFeatureExtractor(params_file)
    extractor.settings["label"] = label

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = extractor.execute(image_path, mask_path)

    # Filter to numeric features only (exclude diagnostics metadata)
    features = {
        k: float(v)
        for k, v in result.items()
        if not k.startswith("diagnostics_") and _is_numeric(v)
    }
    features["patient_id"] = patient_id
    if not save_csv:
        return features

    # Persist to CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame([features])

    if append and output_csv.exists():
        df_existing = pd.read_csv(output_csv)
        df_out = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_out = df_new

    df_out.to_csv(output_csv, index=False)
    logger.info(
        "Saved %d features for '%s' → %s", len(features), patient_id, output_csv
    )
    return features


def _is_numeric(value) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def extract_features_lightweight(
    image_path: str,
    mask_path: str,
    patient_id: str,
    config_path: str = "config/config.yaml",
) -> dict:
    """
    Low-memory feature extraction: only first-order + shape features.

    Disables GLSZM, GLRLM, GLCM, NGTDM, GLDM which can require hundreds of MB.
    Used as fallback when patient is not in the pre-computed CSV.

    Returns
    -------
    features : dict {feature_name: float}
    """
    logger.info("Running lightweight radiomics extraction for '%s'", patient_id)

    from radiomics import featureextractor  # lazy import — avoids DLL load at startup

    settings = {
        "binWidth": 25,          # coarser binning = smaller matrices
        "resampledPixelSpacing": None,
        "label": 1,
        "force2D": False,
    }
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)

    # Disable heavy wavelet/LoG filters and enable only Original image type
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")

    # Enable only fast feature classes
    extractor.disableAllFeatures()
    extractor.enableFeatureClassByName("firstorder")
    extractor.enableFeatureClassByName("shape")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = extractor.execute(image_path, mask_path)

    features = {
        k: float(v)
        for k, v in result.items()
        if not k.startswith("diagnostics_") and _is_numeric(v)
    }
    features["patient_id"] = patient_id
    logger.info(
        "Lightweight extraction complete: %d features for '%s'", len(features), patient_id
    )
    return features



def batch_extract(
    scan_manifest: pd.DataFrame,
    config_path: str = "config/config.yaml",
) -> pd.DataFrame:
    """
    Run extract_features over a manifest DataFrame.

    Parameters
    ----------
    scan_manifest : DataFrame with columns ['patient_id', 'image_path', 'mask_path']

    Returns
    -------
    features_df : DataFrame of all extracted features
    """
    all_features = []
    for _, row in scan_manifest.iterrows():
        try:
            feats = extract_features(
                image_path=row["image_path"],
                mask_path=row["mask_path"],
                patient_id=row["patient_id"],
                config_path=config_path,
                append=False,   # We'll concat at the end
            )
            all_features.append(feats)
        except Exception as exc:
            logger.error("Failed for patient '%s': %s", row["patient_id"], exc)

    df = pd.DataFrame(all_features)
    cfg = _load_config(config_path)
    out_path = Path(cfg["paths"]["processed"]["radiomic_features"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Batch extraction complete. %d rows saved.", len(df))
    return df
