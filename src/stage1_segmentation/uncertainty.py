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
import torch.nn.functional as F
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _enable_dropout(model: torch.nn.Module) -> None:
    """Set all Dropout layers to training mode so they remain stochastic."""
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout) or isinstance(m, torch.nn.Dropout3d):
            m.train()


def mc_dropout_uncertainty(
    model: torch.nn.Module,
    image: torch.Tensor,
    config_path: str = "config/config.yaml",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run T forward passes with dropout active and compute uncertainty.

    Parameters
    ----------
    model  : torch.nn.Module  — segmentation model (must contain Dropout layers)
    image  : torch.Tensor     — preprocessed input (1, C, H, W, D)
    config_path : str

    Returns
    -------
    mean_pred   : np.ndarray (H, W, D) — mean predicted class (argmax of mean probs)
    entropy_map : np.ndarray (H, W, D) — per-voxel predictive entropy [0, log(C)]
    """
    cfg = _load_config(config_path)
    T = cfg["segmentation"].get("mc_dropout_passes", 20)
    threshold = cfg["segmentation"].get("uncertainty_threshold", 0.15)
    device = image.device

    model.eval()
    _enable_dropout(model)

    prob_accumulator: torch.Tensor | None = None

    logger.info("Running %d MC Dropout forward passes...", T)
    with torch.no_grad():
        for t in range(T):
            logits = model(image)                       # (1, C, H, W, D)
            probs = F.softmax(logits, dim=1)            # (1, C, H, W, D)
            if prob_accumulator is None:
                prob_accumulator = probs
            else:
                prob_accumulator = prob_accumulator + probs

    mean_probs = prob_accumulator / T                   # (1, C, H, W, D)
    mean_pred = torch.argmax(mean_probs, dim=1).squeeze(0).cpu().numpy()

    # Predictive entropy: H = -sum(p * log(p + eps))
    eps = 1e-8
    entropy = -(mean_probs * torch.log(mean_probs + eps)).sum(dim=1)
    entropy_map = entropy.squeeze(0).cpu().numpy()

    mean_entropy = float(np.mean(entropy_map))
    logger.info(
        "Mean predictive entropy: %.4f (threshold=%.4f) — %s",
        mean_entropy,
        threshold,
        "⚠ HIGH UNCERTAINTY" if mean_entropy > threshold else "OK",
    )

    return mean_pred, entropy_map
