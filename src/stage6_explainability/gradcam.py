"""
Stage 6 — Grad-CAM Explainability (3D-Native, No External Dependency)
=======================================================================
Generates Grad-CAM heatmaps for the SegResNet 3D segmentation model using
a self-contained hooks-based implementation that works natively with 5D
tensors (B, C, H, W, D) without requiring pytorch-grad-cam.

Algorithm:
  1. Register forward hook on target Conv3d to capture feature activations
  2. Register backward hook to capture gradients w.r.t. that layer
  3. Forward pass → compute score for target class → backward pass
  4. Pool gradients globally (mean over H, W, D) → channel weights
  5. Weighted sum of activations → ReLU → 3D cam volume
  6. Extract central axial slice → normalize → save PNG

Layer resolution (two-stage):
  1. Try the path configured in Config.yaml  (e.g. "encoder.3")
  2. If not found → auto-scan model for the second-to-last Conv3d
     (avoids the 1×1×1 output head which has trivial gradients)

Returns None gracefully on any error — pipeline continues.
"""
from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/Config.yaml") -> dict:
    if not Path(config_path).exists():
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _get_target_layer(model: nn.Module, layer_path: str) -> Optional[nn.Module]:
    """
    Traverse model attribute path like 'encoder.3' to get a submodule.
    Returns None if the path does not exist on the model.
    """
    parts = layer_path.split(".")
    module = model
    for part in parts:
        if hasattr(module, part):
            module = getattr(module, part)
        elif part.isdigit() and hasattr(module, "__getitem__"):
            try:
                module = module[int(part)]
            except (IndexError, TypeError):
                logger.warning("Grad-CAM: index '%s' out of range in '%s'.", part, layer_path)
                return None
        else:
            logger.warning("Grad-CAM: attribute '%s' not found in '%s'.", part, layer_path)
            return None
    return module


def _auto_discover_penultimate_conv(model: nn.Module) -> Optional[nn.Module]:
    """
    Find the second-to-last Conv3d that has learnable weights.
    The last Conv3d is typically the 1×1×1 output head — its gradients are trivial.
    Using the penultimate layer gives richer spatial information.
    """
    convs: List[nn.Module] = [
        m for m in model.modules()
        if isinstance(m, nn.Conv3d) and any(p.requires_grad for p in m.parameters())
    ]
    if len(convs) >= 2:
        layer = convs[-2]
    elif convs:
        layer = convs[-1]
    else:
        return None
    logger.info("Grad-CAM: auto-discovered target Conv3d: %s", layer)
    return layer


def _pad_to_target(
    image: torch.Tensor,
    target: tuple,
) -> tuple:
    """
    Zero-pad (1, C, H, W, D) to at least (1, C, tH, tW, tD).
    Returns (padded_tensor, original_shape_HWD).
    """
    _, _, H, W, D = image.shape
    tH, tW, tD = int(target[0]), int(target[1]), int(target[2])
    pad_h = max(0, tH - H)
    pad_w = max(0, tW - W)
    pad_d = max(0, tD - D)
    if pad_h == 0 and pad_w == 0 and pad_d == 0:
        return image, (H, W, D)
    import torch.nn.functional as F
    # F.pad pads last-dim first: (d_l, d_r, w_l, w_r, h_l, h_r)
    padded = F.pad(image, (0, pad_d, 0, pad_w, 0, pad_h), mode="constant", value=0.0)
    logger.info(
        "Grad-CAM: padded input %s → %s for model compatibility.",
        (H, W, D), tuple(padded.shape[2:]),
    )
    return padded, (H, W, D)


def _gradcam_3d(
    model: nn.Module,
    image: torch.Tensor,        # (1, C, H, W, D)
    target_layer: nn.Module,
    target_class: int,
    roi_size: tuple[int, int, int] = (240, 240, 160),
) -> Optional[np.ndarray]:
    """
    Self-contained Grad-CAM for 3D models using PyTorch hooks.

    Returns a normalised float32 ndarray of shape (H', W', D') in [0, 1],
    or None on failure.
    """
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def _fwd_hook(module, inp, out):
        activations.append(out)          # (1, C', H', W', D')

    def _bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])    # (1, C', H', W', D')

    fwd_h = target_layer.register_forward_hook(_fwd_hook)
    bwd_h = target_layer.register_full_backward_hook(_bwd_hook)

    # Pad to model's expected spatial size to avoid skip-connection size mismatches
    image_padded, orig_spatial = _pad_to_target(image, roi_size)

    try:
        model.eval()

        with torch.enable_grad():
            output = model(image_padded)        # (1, num_classes, H', W', D')

            if output.dim() != 5 or output.shape[1] <= target_class:
                logger.warning(
                    "Grad-CAM: unexpected output shape %s for target_class=%d.",
                    tuple(output.shape), target_class,
                )
                return None

            # Score = mean spatial activation of the target class channel
            score = output[0, target_class].mean()
            model.zero_grad()
            score.backward()

        if not activations or not gradients:
            logger.warning("Grad-CAM: hooks did not capture activations/gradients.")
            return None

        act = activations[0].detach()   # (1, C', H', W', D')
        grad = gradients[0].detach()    # (1, C', H', W', D')

        # Global-average-pool gradients over spatial dims → channel weights
        weights = grad.mean(dim=(2, 3, 4), keepdim=True)   # (1, C', 1, 1, 1)

        # Weighted sum + ReLU
        cam = (weights * act).sum(dim=1, keepdim=True)      # (1, 1, H', W', D')
        cam = torch.relu(cam)[0, 0]                         # (H', W', D')

        cam_np = cam.cpu().numpy().astype(np.float32)

        # Normalise to [0, 1]
        c_min, c_max = cam_np.min(), cam_np.max()
        if c_max - c_min < 1e-8:
            logger.warning("Grad-CAM: activation map is flat (all same value).")
            return None
        cam_np = (cam_np - c_min) / (c_max - c_min)
        return cam_np

    except Exception as exc:
        logger.warning("Grad-CAM _gradcam_3d failed: %s", exc)
        return None
    finally:
        fwd_h.remove()
        bwd_h.remove()
        activations.clear()
        gradients.clear()
        gc.collect()


def generate_gradcam(
    model: nn.Module,
    image: torch.Tensor,
    patient_id: str = "patient",
    target_class: int = 2,
    config_path: str = "config/Config.yaml",
    slice_idx: Optional[int] = None,
) -> Optional[str]:
    """
    Compute Grad-CAM for a 3D segmentation model and save a heatmap PNG.

    Parameters
    ----------
    model        : torch.nn.Module  (SegResNet, in eval mode)
    image        : (1, C, H, W, D)  preprocessed input tensor
    patient_id   : str              used to name the output file
    target_class : int              label channel to explain
                                    0=NCR, 1=ED, 2=ET (default ET=2)
    config_path  : str
    slice_idx    : int or None      axial slice index (defaults to middle)

    Returns
    -------
    png_path : str — absolute path to saved heatmap PNG,
               or None if Grad-CAM cannot be computed.
    """
    try:
        cfg = _load_config(config_path)
        layer_path = cfg.get("explainability", {}).get("gradcam_target_layer", "")
        save_dir = Path(cfg.get("explainability", {}).get("gradcam_save_dir", "reports/gradcam"))
        save_dir.mkdir(parents=True, exist_ok=True)

        # ── Layer resolution ───────────────────────────────────────────────────
        target_layer = None
        if layer_path:
            target_layer = _get_target_layer(model, layer_path)
        if target_layer is None:
            logger.info("Grad-CAM: configured layer not found. Trying auto-discovery...")
            target_layer = _auto_discover_penultimate_conv(model)
        if target_layer is None:
            logger.warning("Grad-CAM: no suitable Conv3d layer found — skipping.")
            return None

        # Read roi_size from MONAI bundle so we pad inputs to the exact expected size.
        try:
            import json as _json
            _bundle_dir = Path(cfg.get("paths", {}).get(
                "model_bundle", "models/pretrained/brats_mri_segmentation"
            ))
            _inf_cfg = _bundle_dir / "configs" / "inference.json"
            if _inf_cfg.exists():
                _rs = _json.load(open(_inf_cfg)).get("inferer", {}).get("roi_size", [240, 240, 160])
                roi_size: tuple = tuple(int(x) for x in _rs)
            else:
                roi_size = (240, 240, 160)
        except Exception:
            roi_size = (240, 240, 160)
        logger.info("Grad-CAM: roi_size for padding = %s", roi_size)

        cam_3d = _gradcam_3d(model, image, target_layer, target_class, roi_size=roi_size)
        if cam_3d is None:
            return None


        # ── Extract axial slice from cam and MRI ───────────────────────────────
        # image: (1, C, H, W, D);  cam_3d: (H', W', D') — may differ if target_layer
        # has stride/pooling. Use the spatial ratio to find the matching slice index.
        D_img = image.shape[-1]
        D_cam = cam_3d.shape[-1]
        mid_img = slice_idx if slice_idx is not None else D_img // 2
        mid_cam = int(mid_img * D_cam / max(D_img, 1))
        mid_cam = max(0, min(mid_cam, D_cam - 1))

        cam_2d = cam_3d[:, :, mid_cam]  # (H', W')

        # Bilinear upsample cam to MRI slice size if needed
        H_img, W_img = image.shape[2], image.shape[3]
        if cam_2d.shape != (H_img, W_img):
            from PIL import Image as _PILImage
            cam_pil = _PILImage.fromarray((cam_2d * 255).astype(np.uint8))
            cam_pil = cam_pil.resize((W_img, H_img), _PILImage.BILINEAR)
            cam_2d = np.array(cam_pil, dtype=np.float32) / 255.0

        # MRI background — use T1c channel (index 0), middle axial slice
        mri_np = image[0, 0, :, :, mid_img].cpu().numpy()
        mri_norm = (mri_np - mri_np.min()) / (mri_np.max() - mri_np.min() + 1e-8)

        # ── Save PNG ───────────────────────────────────────────────────────────
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(
            f"Grad-CAM — Patient {patient_id} | Axial slice {mid_img} | Class: ET",
            fontsize=13,
        )

        axes[0].imshow(mri_norm, cmap="gray")
        axes[0].set_title("T1ce (Input)")
        axes[0].axis("off")

        axes[1].imshow(cam_2d, cmap="jet", vmin=0, vmax=1)
        axes[1].set_title("Grad-CAM Heatmap")
        axes[1].axis("off")

        axes[2].imshow(mri_norm, cmap="gray", alpha=0.6)
        axes[2].imshow(cam_2d, cmap="jet", alpha=0.5, vmin=0, vmax=1)
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        plt.tight_layout()
        png_path = save_dir / f"gradcam_{patient_id}_slice{mid_img}.png"
        plt.savefig(png_path, dpi=120, bbox_inches="tight")
        plt.close(fig)

        logger.info(
            "Grad-CAM saved → %s  (class=%d, slice=%d, cam_min=%.3f, cam_max=%.3f)",
            png_path, target_class, mid_img, cam_2d.min(), cam_2d.max(),
        )
        return str(png_path)

    except Exception as exc:
        logger.warning(
            "Grad-CAM failed: %s — returning None. This is non-fatal; pipeline continues.", exc
        )
        return None
