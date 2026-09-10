"""
Stage 6 — Grad-CAM Explainability (Robust)
===========================================
Generates Grad-CAM heatmaps for the SegResNet segmentation CNN.

Two-stage layer resolution:
  1. Try the path configured in Config.yaml  (e.g. "encoder.3")
  2. If not found → auto-scan model for the last Conv3d with requires_grad weights

The heatmap is computed on a 2D central axial slice extracted from the 3D volume,
saved as a PNG image to reports/gradcam/, and the file path is returned.
Returns None gracefully if pytorch-grad-cam is not installed or any error occurs.

Install: pip install grad-cam
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    if not Path(config_path).exists():
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _get_target_layer(model: torch.nn.Module, layer_path: str) -> Optional[torch.nn.Module]:
    """
    Traverse model attribute path like 'encoder.3' to get a submodule.
    Returns None if the path does not exist on the model.
    """
    parts = layer_path.split(".")
    module = model
    for part in parts:
        # Support both attribute access and integer indexing for Sequential/ModuleList
        if hasattr(module, part):
            module = getattr(module, part)
        elif part.isdigit() and hasattr(module, "__getitem__"):
            try:
                module = module[int(part)]
            except (IndexError, TypeError):
                logger.warning(
                    "Grad-CAM: index '%s' out of range in layer path '%s'. "
                    "Will try auto-discovery.",
                    part, layer_path,
                )
                return None
        else:
            logger.warning(
                "Grad-CAM: attribute '%s' not found in layer path '%s'. "
                "Will try auto-discovery.",
                part, layer_path,
            )
            return None
    return module


def _auto_discover_last_conv(model: torch.nn.Module) -> Optional[torch.nn.Module]:
    """
    Fallback: scan all modules and return the last Conv3d that has learnable weights.
    This works for any 3D CNN architecture.
    """
    last_conv = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv3d) and any(p.requires_grad for p in module.parameters()):
            last_conv = module
    if last_conv is not None:
        logger.info("Grad-CAM: auto-discovered last Conv3d layer: %s", last_conv)
    return last_conv


def generate_gradcam(
    model: torch.nn.Module,
    image: torch.Tensor,
    patient_id: str = "patient",
    target_class: int = 2,
    config_path: str = "config/config.yaml",
    slice_idx: Optional[int] = None,
) -> Optional[str]:
    """
    Compute Grad-CAM for a 3D segmentation model and save a heatmap PNG.

    Parameters
    ----------
    model        : torch.nn.Module  (in eval mode)
    image        : (1, C, H, W, D)  preprocessed input tensor
    patient_id   : str              used to name the output file
    target_class : int              label channel to explain
                                    0=TC, 1=WT, 2=ET (default ET=2)
    config_path  : str
    slice_idx    : int or None      axial slice index (defaults to middle)

    Returns
    -------
    png_path : str — absolute path to saved heatmap PNG,
               or None if Grad-CAM cannot be computed.
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget
    except ImportError:
        logger.warning(
            "pytorch-grad-cam not installed — skipping Grad-CAM. "
            "Install with: pip install grad-cam"
        )
        return None

    try:
        cfg = _load_config(config_path)
        layer_path = cfg["explainability"]["gradcam_target_layer"]
        save_dir = Path(cfg["explainability"].get("gradcam_save_dir", "reports/gradcam"))
        save_dir.mkdir(parents=True, exist_ok=True)

        # ── Layer resolution ───────────────────────────────────────────────────
        target_layer = _get_target_layer(model, layer_path)
        if target_layer is None:
            logger.info("Grad-CAM: configured layer not found. Trying auto-discovery...")
            target_layer = _auto_discover_last_conv(model)
        if target_layer is None:
            logger.warning("Grad-CAM: no suitable layer found — skipping.")
            return None

        # ── Extract 2D central axial slice ─────────────────────────────────────
        D = image.shape[-1]
        idx = slice_idx if slice_idx is not None else D // 2
        image_2d = image[..., idx].clone()  # (1, C, H, W)

        # Grad-CAM target: explain the `target_class` channel output
        targets = [SemanticSegmentationTarget(target_class, mask=None)]

        with GradCAM(model=model, target_layers=[target_layer]) as cam:
            cam_map = cam(input_tensor=image_2d, targets=targets)  # (1, H, W)

        cam_2d = cam_map[0]  # (H, W) float32 in [0, 1]

        # ── Save heatmap as PNG ────────────────────────────────────────────────
        try:
            import matplotlib
            matplotlib.use("Agg")  # non-interactive backend — safe for Streamlit
            import matplotlib.pyplot as plt
            import matplotlib.cm as cm

            # Overlay: take the first MRI channel (T1c) as background
            mri_slice = image_2d[0, 0].cpu().numpy()  # (H, W)
            mri_norm = (mri_slice - mri_slice.min()) / (mri_slice.max() - mri_slice.min() + 1e-8)

            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            fig.suptitle(f"Grad-CAM — Patient {patient_id} | Axial slice {idx}", fontsize=13)

            axes[0].imshow(mri_norm, cmap="gray")
            axes[0].set_title("T1ce (Input)")
            axes[0].axis("off")

            axes[1].imshow(cam_2d, cmap="jet")
            axes[1].set_title("Grad-CAM Heatmap")
            axes[1].axis("off")

            axes[2].imshow(mri_norm, cmap="gray", alpha=0.6)
            axes[2].imshow(cam_2d, cmap="jet", alpha=0.5)
            axes[2].set_title("Overlay")
            axes[2].axis("off")

            plt.tight_layout()
            png_path = save_dir / f"gradcam_{patient_id}_slice{idx}.png"
            plt.savefig(png_path, dpi=120, bbox_inches="tight")
            plt.close(fig)

            logger.info(
                "Grad-CAM saved → %s  (class=%d, slice=%d, min=%.3f, max=%.3f)",
                png_path, target_class, idx, cam_2d.min(), cam_2d.max(),
            )
            return str(png_path)

        except Exception as plot_err:
            logger.warning("Grad-CAM: matplotlib save failed: %s — returning None.", plot_err)
            return None

    except Exception as exc:
        logger.warning(
            "Grad-CAM failed: %s — returning None. This is non-fatal; pipeline continues.",
            exc,
        )
        return None
