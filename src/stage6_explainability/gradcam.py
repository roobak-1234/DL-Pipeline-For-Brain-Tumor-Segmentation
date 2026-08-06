"""
Stage 6 — Grad-CAM Explainability
====================================
Generates Grad-CAM heatmaps for the segmentation CNN (Stage 1).
Uses pytorch-grad-cam (pip: grad-cam).

The heatmap highlights which spatial regions most influenced the model's
prediction for a given output class (e.g., enhancing tumour label = 3).
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import yaml
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _get_target_layer(model: torch.nn.Module, layer_path: str) -> torch.nn.Module:
    """
    Traverse model attribute path like 'encoder.layer4' to get a submodule.
    """
    parts = layer_path.split(".")
    module = model
    for part in parts:
        module = getattr(module, part)
    return module


def generate_gradcam(
    model: torch.nn.Module,
    image: torch.Tensor,
    target_class: int = 3,
    config_path: str = "config/config.yaml",
    slice_idx: Optional[int] = None,
) -> np.ndarray:
    """
    Compute Grad-CAM for one 3-D segmentation prediction.

    Because Grad-CAM is designed for 2-D, we extract a central axial
    slice from the 3-D volume and compute the heatmap on that slice.

    Parameters
    ----------
    model        : torch.nn.Module  (in eval mode)
    image        : (1, C, H, W, D)  preprocessed input tensor
    target_class : int  label index to explain (default 3 = ET)
    config_path  : str
    slice_idx    : int or None  — axial slice index (defaults to middle)

    Returns
    -------
    cam_2d : (H, W) numpy array of Grad-CAM activations [0, 1]
    """
    cfg = _load_config(config_path)
    layer_path = cfg["explainability"]["gradcam_target_layer"]

    target_layer = _get_target_layer(model, layer_path)

    # Extract 2-D slice along depth axis
    D = image.shape[-1]
    idx = slice_idx if slice_idx is not None else D // 2
    image_2d = image[..., idx]                        # (1, C, H, W)

    targets = [SemanticSegmentationTarget(target_class, mask=None)]

    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        cam_map = cam(input_tensor=image_2d, targets=targets)  # (1, H, W)

    cam_2d = cam_map[0]                               # (H, W)
    logger.info(
        "Grad-CAM computed for class=%d slice=%d  min=%.3f max=%.3f",
        target_class, idx, cam_2d.min(), cam_2d.max(),
    )
    return cam_2d
