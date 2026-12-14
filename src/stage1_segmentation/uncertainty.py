"""
Stage 1 — MC Dropout Uncertainty Estimation
============================================
Performs T stochastic forward passes with dropout active (MC Dropout)
and returns per-voxel predictive entropy as an uncertainty map.

Reference:
  Gal & Ghahramani (2016) "Dropout as a Bayesian Approximation"
  https://arxiv.org/abs/1506.02142
"""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import torch
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _enable_dropout(model: torch.nn.Module) -> None:
    """Set all Dropout layers to training mode so they remain stochastic."""
    for m in model.modules():
        if isinstance(m, torch.nn.modules.dropout._DropoutNd):
            m.train()


def mc_dropout_uncertainty(
    model: torch.nn.Module,
    image: torch.Tensor,
    config_path: str = "config/config.yaml",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run T forward passes with dropout active and compute uncertainty.

    The BraTS SegResNet is multi-label (TC, WT, ET channels, each with a sigmoid), so uncertainty is the
    binary predictive entropy of each channel's mean probability, averaged over channels.
    Inference uses the same 128^3 sliding window as run_inference, so full-size scans work.

    Returns
    -------
    mean_pred   : np.ndarray (H, W, D) — argmax over channels of mean probabilities
    entropy_map : np.ndarray (H, W, D) — per-voxel entropy in [0, ln 2]
    """
    from monai.inferers import sliding_window_inference

    cfg = _load_config(config_path)
    T = cfg["segmentation"].get("mc_dropout_passes", 20)
    threshold = cfg["segmentation"].get("uncertainty_threshold", 0.15)

    model.eval()
    _enable_dropout(model)

    prob_sum: torch.Tensor | None = None
    logger.info("Running %d MC Dropout forward passes...", T)
    with torch.no_grad():
        for _ in range(T):
            logits = sliding_window_inference(image, roi_size=(128, 128, 128), sw_batch_size=1,
                                              predictor=model, overlap=0.25, mode="gaussian")
            probs = torch.sigmoid(logits)
            prob_sum = probs if prob_sum is None else prob_sum + probs
    model.eval()  # leave the model deterministic for later callers (it is cached)

    p = (prob_sum / T).clamp(1e-6, 1 - 1e-6)              # (1, C, H, W, D)
    entropy = -(p * torch.log(p) + (1 - p) * torch.log(1 - p)).mean(dim=1)
    mean_pred = torch.argmax(p, dim=1).squeeze(0).cpu().numpy()
    entropy_map = entropy.squeeze(0).cpu().numpy()

    logger.info("Mean predictive entropy (whole volume): %.4f (review threshold applies to tumour region: %.4f)",
                float(entropy_map.mean()), threshold)
    return mean_pred, entropy_map


def tumour_uncertainty(entropy_map: np.ndarray, mask: np.ndarray) -> float:
    """Mean entropy inside the predicted tumour (whole-volume mean is dominated by easy background)."""
    if entropy_map.shape == mask.shape and np.any(mask > 0):
        return float(entropy_map[mask > 0].mean())
    return float(entropy_map.mean())
