"""
Stage 1 — 3D Segmentation Mask Export
=====================================
Saves the 3D predicted tumor segmentation mask as a standard medical NIfTI file (.nii.gz)
in the designated masks directory (e.g., segmented_masks/).
"""
from __future__ import annotations

import gc
import logging
from pathlib import Path

import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)


def save_segmentation_nifti(
    mask_3d: np.ndarray,
    ref_nifti_path: str | Path,
    output_path: str | Path,
) -> Path:
    """
    Save the 3D segmentation mask as a compressed NIfTI (.nii.gz) file,
    copying geometry (affine + header) from the reference MRI scan.

    Parameters
    ----------
    mask_3d        : np.ndarray (H, W, D) — 3D predicted integer tumor mask
    ref_nifti_path : str | Path           — Reference MRI scan path (to copy geometry)
    output_path    : str | Path           — Destination path for the .nii.gz mask

    Returns
    -------
    output_path    : Path
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ref_img = nib.load(str(ref_nifti_path))
    affine = getattr(ref_img, "affine", np.eye(4)).copy()
    header = getattr(ref_img, "header", None)
    if header is not None and not isinstance(header, (nib.Nifti1Header, nib.AnalyzeHeader)):
        header = None

    del ref_img
    gc.collect()

    mask_nifti = nib.Nifti1Image(mask_3d.astype(np.uint8), affine, header)
    nib.save(mask_nifti, str(out_path))
    del mask_nifti
    gc.collect()
    logger.info("Saved 3D segmentation mask NIfTI → %s", out_path)
    return out_path
