"""
Stage 1 — Load Pretrained Segmentation Model
=============================================
Loads a MONAI BraTS bundle or a locally stored nnU-Net checkpoint.
The model is returned ready for inference (eval mode, device placed).
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_monai_bundle(config_path: str = "config/config.yaml") -> torch.nn.Module:
    """
    Download (if needed) and load the MONAI BraTS segmentation bundle.

    Returns
    -------
    model : torch.nn.Module
        Network in eval mode, placed on the configured device.
    """
    cfg = _load_config(config_path)
    seg_cfg = cfg["segmentation"]
    pretrained_dir = Path(cfg["paths"]["models"]["pretrained_dir"])
    pretrained_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(seg_cfg.get("device", "cpu"))
    bundle_name = seg_cfg.get("model_name", "brats_mri_segmentation")

    # Fast path: Direct SegResNet loading if weights exist on disk
    model_pt = pretrained_dir / bundle_name / "models" / "model.pt"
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
        logger.info("SegResNet model loaded successfully.")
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
    logger.info("Model loaded successfully.")
    return model


def load_nnunet_checkpoint(
    checkpoint_path: str,
    config_path: str = "config/config.yaml",
) -> torch.nn.Module:
    """
    Load an nnU-Net v2 checkpoint from disk.

    Parameters
    ----------
    checkpoint_path : str
        Path to the .pth checkpoint file produced by nnUNetv2_train.

    Returns
    -------
    model : torch.nn.Module in eval mode.
    """
    cfg = _load_config(config_path)
    device = torch.device(cfg["segmentation"].get("device", "cpu"))

    logger.info("Loading nnUNet checkpoint from '%s'", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # nnU-Net v2 saves model state inside 'network_weights'
    # Adjust key based on actual checkpoint structure if needed.
    if "network_weights" in checkpoint:
        from nnunetv2.architectures.network_architectures.plain_conv_unet import (
            PlainConvUNet,
        )
        model = PlainConvUNet(**checkpoint["init_args"])
        model.load_state_dict(checkpoint["network_weights"])
    else:
        raise KeyError(
            "Unexpected checkpoint format. Expected key 'network_weights'. "
            f"Got keys: {list(checkpoint.keys())}"
        )

    model.to(device).eval()
    logger.info("nnUNet checkpoint loaded.")
    return model
