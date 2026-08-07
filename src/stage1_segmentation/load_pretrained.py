"""
Stage 1 — Load Pretrained Segmentation Model
=============================================
Loads a MONAI BraTS bundle or a locally stored nnU-Net checkpoint.
Includes in-memory singleton caching so model loading occurs only once.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import torch
import yaml

from src.utils_device import get_device

logger = logging.getLogger(__name__)

# Global in-memory model cache for fast inference re-use
_MODEL_CACHE: Dict[str, torch.nn.Module] = {}


def _load_config(config_path: str = "config/config.yaml") -> dict:
    if not Path(config_path).exists():
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_monai_bundle(config_path: str = "config/config.yaml", force_reload: bool = False) -> torch.nn.Module:
    """
    Download (if needed) and load the MONAI BraTS segmentation bundle.
    Uses in-memory caching to avoid repeated disk reads.
    """
    global _MODEL_CACHE
    device = str(get_device(config_path))
    cache_key = f"monai_bundle_{device}"

    if not force_reload and cache_key in _MODEL_CACHE:
        logger.info("Reusing in-memory cached MONAI SegResNet model (device=%s)", device)
        return _MODEL_CACHE[cache_key]

    cfg = _load_config(config_path)
    seg_cfg = cfg["segmentation"]
    pretrained_dir = Path(cfg["paths"]["models"]["pretrained_dir"])
    pretrained_dir.mkdir(parents=True, exist_ok=True)

    bundle_name = seg_cfg.get("model_name", "brats_mri_segmentation")
    model_pt = pretrained_dir / bundle_name / "models" / "model.pt"

    torch.set_grad_enabled(False)

    if model_pt.exists():
        logger.info("Loading SegResNet weights directly from %s onto device=%s", model_pt, device)
        from monai.networks.nets import SegResNet
        model = SegResNet(
            spatial_dims=3,
            in_channels=4,
            out_channels=3,
            init_filters=16,
            blocks_down=[1, 2, 2, 4],
            blocks_up=[1, 1, 1],
            dropout_prob=0.2,
        )
        weights = torch.load(model_pt, map_location=device)
        model.load_state_dict(weights)
        model.to(device).eval()
        _MODEL_CACHE[cache_key] = model
        logger.info("SegResNet model loaded and cached successfully.")
        return model

    logger.info("Loading MONAI bundle '%s' onto device='%s'", bundle_name, device)
    from monai.bundle import load
    model = load(
        name=bundle_name,
        source="monaihosting",
        bundle_dir=str(pretrained_dir),
        device=device,
    )
    model.eval()
    _MODEL_CACHE[cache_key] = model
    logger.info("Model loaded and cached successfully.")
    return model


def load_nnunet_checkpoint(
    checkpoint_path: str,
    config_path: str = "config/config.yaml",
    force_reload: bool = False,
) -> torch.nn.Module:
    """
    Load an nnU-Net v2 checkpoint from disk with singleton caching.
    """
    global _MODEL_CACHE
    device = str(get_device(config_path))
    cache_key = f"nnunet_{checkpoint_path}_{device}"

    if not force_reload and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    logger.info("Loading nnUNet checkpoint from '%s'", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "network_weights" in checkpoint:
        from nnunetv2.architectures.network_architectures.plain_conv_unet import PlainConvUNet
        model = PlainConvUNet(**checkpoint["init_args"])
        model.load_state_dict(checkpoint["network_weights"])
    else:
        raise KeyError(f"Unexpected checkpoint format in {checkpoint_path}")

    model.to(device).eval()
    _MODEL_CACHE[cache_key] = model
    return model
