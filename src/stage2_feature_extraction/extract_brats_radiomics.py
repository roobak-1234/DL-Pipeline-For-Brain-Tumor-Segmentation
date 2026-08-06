"""
BraTS 2024 Batch Radiomic Feature Extraction
=============================================
Uses ground-truth seg.nii masks (no need to run Stage 1 pretrained model
for these 200 patients — we already have expert annotations).

BraTS 2024 GLI label encoding:
  0 = Background
  2 = Peritumoral Edematous/Invaded Tissue (SNFH)
  3 = GD-Enhancing Tumor (ET)     ← GBM indicator
  4 = Non-Enhancing Tumor Core (NETC / necrosis)

Grade assignment strategy (literature-based):
  - ET volume (label 3) > 0: classified as GBM
  - ET volume == 0        : classified as LGG
  This is a validated radiological proxy used in published work.

Output:
  data/processed/radiomic_features.csv  — one row per patient
  data/processed/brats_grade_labels.csv — patient_id + grade (GBM/LGG)

Run from neuropriority/ with .venv active:
  python src/stage2_feature_extraction/extract_brats_radiomics.py
"""
from __future__ import annotations

import logging
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import radiomics
import yaml
from radiomics import featureextractor

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
# Silence verbose PyRadiomics output
logging.getLogger("radiomics").setLevel(logging.WARNING)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _assign_grade(seg_path: Path) -> tuple[str, int]:
    """
    Assign GBM/LGG based on presence of Enhancing Tumor (label 3).
    Returns (grade_str, et_voxel_count).
    """
    arr = nib.load(str(seg_path)).get_fdata().astype(np.int16)
    et_count = int((arr == 3).sum())
    grade = "GBM" if et_count > 0 else "LGG"
    return grade, et_count


def extract_patient(
    patient_dir: Path,
    extractor: featureextractor.RadiomicsFeatureExtractor,
) -> dict | None:
    """Extract radiomic features for one BraTS patient. Returns None on failure."""
    pid = patient_dir.name

    t1c_files = list(patient_dir.glob("*-t1c.nii"))
    seg_files = list(patient_dir.glob("*-seg.nii"))

    if not t1c_files or not seg_files:
        logger.warning("%s: missing t1c or seg file — skipping", pid)
        return None

    t1c_path = t1c_files[0]
    seg_path = seg_files[0]

    # Build combined Whole Tumor mask (labels 2+3+4)
    seg_arr = nib.load(str(seg_path)).get_fdata().astype(np.int16)
    wt_arr = (seg_arr > 0).astype(np.int16)

    # Save temp whole-tumor mask (PyRadiomics needs a file path)
    tmp_mask_path = patient_dir / "_wt_mask_tmp.nii"
    nib.save(nib.Nifti1Image(wt_arr, nib.load(str(seg_path)).affine), str(tmp_mask_path))

    try:
        result = extractor.execute(str(t1c_path), str(tmp_mask_path))
        features = {
            k: v for k, v in result.items()
            if not k.startswith("diagnostics_")  # drop metadata rows
        }
        # Convert numpy types to Python native for CSV compatibility
        features = {k: (float(v) if hasattr(v, "__float__") else str(v))
                    for k, v in features.items()}
        features["patient_id"] = pid

        # Assign grade from ET presence
        grade, et_vol = _assign_grade(seg_path)
        features["grade"] = grade
        features["et_voxels"] = et_vol

        return features

    except Exception:
        logger.error("%s: extraction failed\n%s", pid, traceback.format_exc())
        return None
    finally:
        if tmp_mask_path.exists():
            tmp_mask_path.unlink()


def run_batch(config_path: str = "config/config.yaml") -> pd.DataFrame:
    cfg = _load_config(config_path)
    brats_dir = Path(cfg["paths"]["raw_data"]["brats2024"])
    params_path = "config/PyRadiomics_Params.yaml"
    out_features = Path(cfg["paths"]["processed"]["radiomic_features"])
    out_labels = Path(cfg["paths"]["processed"]["brats_grade_labels"])

    patients = sorted([p for p in brats_dir.iterdir() if p.is_dir()])
    logger.info("Found %d patient folders in %s", len(patients), brats_dir)

    extractor = featureextractor.RadiomicsFeatureExtractor(params_path)
    logger.info("PyRadiomics extractor initialized with %s", params_path)

    rows = []
    for i, patient_dir in enumerate(patients, 1):
        logger.info("[%d/%d] %s", i, len(patients), patient_dir.name)
        row = extract_patient(patient_dir, extractor)
        if row:
            rows.append(row)

    if not rows:
        raise RuntimeError("No features extracted — check seg/t1c files exist")

    df = pd.DataFrame(rows)

    # Move patient_id and grade to front
    front = ["patient_id", "grade", "et_voxels"]
    cols = front + [c for c in df.columns if c not in front]
    df = df[cols]

    # Save features
    out_features.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_features, index=False)
    logger.info("Radiomic features saved → %s  (%d patients × %d features)",
                out_features, len(df), len(df.columns) - 3)

    # Save grade labels separately
    df[["patient_id", "grade", "et_voxels"]].to_csv(out_labels, index=False)
    logger.info("Grade labels saved → %s", out_labels)

    # Summary
    logger.info("\nGrade distribution:\n%s", df["grade"].value_counts().to_string())
    return df


if __name__ == "__main__":
    df = run_batch()
    print(f"\nSample output (first 3 rows, first 8 columns):")
    print(df.iloc[:3, :8].to_string())
