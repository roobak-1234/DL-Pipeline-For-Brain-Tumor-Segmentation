"""
Stage 1 — Mask Export & Visualization Compatibility
===================================================
Re-exports save_segmentation_nifti from export_mask.
"""
from __future__ import annotations

from src.stage1_segmentation.export_mask import save_segmentation_nifti

__all__ = ["save_segmentation_nifti"]
