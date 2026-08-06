"""
Stage 5 — Brain Atlas Location Lookup
=======================================
Uses nilearn to map a tumor centroid (MNI152 voxel coordinate) to
a named brain region from the Harvard-Oxford atlas.
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def mask_to_mni_centroid(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """
    Compute the centre-of-mass of the tumor mask in MNI152 mm coordinates.

    Parameters
    ----------
    mask   : (H, W, D) integer label array (nonzero = tumor)
    affine : (4, 4) voxel-to-mm affine matrix from the NIfTI header

    Returns
    -------
    centroid_mm : (3,) array [x, y, z] in MNI mm space
    """
    voxels = np.argwhere(mask > 0)
    if len(voxels) == 0:
        raise ValueError("Mask contains no tumor voxels (all zeros).")
    centroid_vox = voxels.mean(axis=0)               # (3,)
    centroid_mm = affine[:3, :3] @ centroid_vox + affine[:3, 3]
    return centroid_mm


def lookup_atlas_region(
    centroid_mm: np.ndarray,
    config_path: str = "config/config.yaml",
) -> Tuple[str, List[str]]:
    """
    Look up the named brain region for a centroid using the Harvard-Oxford atlas.

    Parameters
    ----------
    centroid_mm : (3,) MNI mm coordinate

    Returns
    -------
    primary_region  : str   — name of the most overlapping region
    all_regions     : list  — all regions with >0% overlap at the voxel
    """
    from nilearn import datasets
    from nilearn.image import resample_to_img
    import nibabel as nib

    cfg = _load_config(config_path)
    critical_regions = cfg["priority_score"]["critical_regions"]

    atlas = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    if hasattr(atlas["maps"], "get_fdata"):
        atlas_img = atlas["maps"]
    else:
        atlas_img = nib.load(atlas["maps"])
    labels = atlas["labels"]

    # Convert mm → voxel indices in atlas space
    inv_affine = np.linalg.inv(atlas_img.affine)
    vox_coord = (inv_affine[:3, :3] @ centroid_mm + inv_affine[:3, 3]).astype(int)
    vox_coord = np.clip(vox_coord, 0, np.array(atlas_img.shape) - 1)

    atlas_data = atlas_img.get_fdata()
    label_idx = int(atlas_data[tuple(vox_coord)])
    primary_region = labels[label_idx] if label_idx < len(labels) else "Unknown"

    is_critical = primary_region in critical_regions
    logger.info(
        "Atlas lookup: centroid=%s → region='%s'  critical=%s",
        centroid_mm.tolist(), primary_region, is_critical,
    )
    return primary_region, [primary_region]
