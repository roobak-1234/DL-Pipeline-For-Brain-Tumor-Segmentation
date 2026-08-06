"""
Device Selection Utility
========================
Provides dynamic device selection for PyTorch operations across the pipeline.
Defaults to CPU, but automatically checks for and selects GPU (CUDA) if available.
"""
from __future__ import annotations

import logging
import torch
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except Exception:
        return {}


def get_device(config_path: str = "config/config.yaml") -> torch.device:
    """
    Get the execution device for PyTorch operations.

    Behavior:
    1. Checks if PyTorch detects an available GPU (`torch.cuda.is_available()`).
    2. If GPU is available, uses CUDA (`cuda`).
    3. If GPU is not available, defaults to CPU (`cpu`).

    Parameters
    ----------
    config_path : str
        Path to config.yaml file.

    Returns
    -------
    torch.device
        Selected PyTorch device instance.
    """
    cfg = _load_config(config_path)
    seg_cfg = cfg.get("segmentation", {}) if isinstance(cfg, dict) else {}
    configured_device = str(seg_cfg.get("device", "auto")).lower() if seg_cfg else "auto"

    if configured_device == "cuda":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info("GPU explicitly requested and available: %s (%s)", device, torch.cuda.get_device_name(0))
        else:
            device = torch.device("cpu")
            logger.warning("GPU explicitly requested but CUDA is not available. Falling back to default CPU.")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("GPU available: running pipeline on GPU (%s: %s).", device, torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        logger.info("GPU check completed (none found). Defaulting pipeline execution to CPU.")

    return device
