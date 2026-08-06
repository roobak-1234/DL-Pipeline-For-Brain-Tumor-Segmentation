"""
Stage 1 — Boundary-Aware Loss
==============================
Used only when fine-tuning the segmentation model.
Not required for pure inference — see inference.py.

Implements a compound loss:
  L = w_dice * DiceLoss + w_bce * BCELoss + w_bd * BoundaryLoss

Reference:
  Kervadec et al. (2019) "Boundary loss for highly unbalanced segmentation"
  https://arxiv.org/abs/1812.07032
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceLoss


class BoundaryAwareLoss(nn.Module):
    """
    Compound loss that adds a soft boundary penalty to Dice + BCE.

    Parameters
    ----------
    w_dice : float   weight for Dice loss component
    w_bce  : float   weight for binary cross-entropy component
    w_bd   : float   weight for boundary distance loss component
    """

    def __init__(
        self,
        w_dice: float = 0.5,
        w_bce: float = 0.3,
        w_bd: float = 0.2,
        include_background: bool = False,
    ) -> None:
        super().__init__()
        self.w_dice = w_dice
        self.w_bce = w_bce
        self.w_bd = w_bd
        self.dice_loss = DiceLoss(
            include_background=include_background,
            to_onehot_y=True,
            softmax=True,
        )

    def _boundary_loss(
        self, pred_soft: torch.Tensor, dist_map: torch.Tensor
    ) -> torch.Tensor:
        """
        Boundary loss = mean of (pred_probability * distance_to_boundary).

        Parameters
        ----------
        pred_soft : (B, C, H, W, D)  softmax probabilities
        dist_map  : (B, C, H, W, D)  pre-computed signed distance maps for each class
        """
        return (pred_soft * dist_map).mean()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        dist_maps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        logits    : (B, C, H, W, D)  raw network output
        targets   : (B, 1, H, W, D)  integer class labels
        dist_maps : (B, C, H, W, D)  signed distance maps (optional; zeros if None)

        Returns
        -------
        loss : scalar tensor
        """
        pred_soft = F.softmax(logits, dim=1)

        loss_dice = self.dice_loss(logits, targets)
        loss_bce = F.cross_entropy(logits, targets.squeeze(1).long())

        if dist_maps is not None and self.w_bd > 0:
            loss_bd = self._boundary_loss(pred_soft, dist_maps)
        else:
            loss_bd = torch.tensor(0.0, device=logits.device)

        total = (
            self.w_dice * loss_dice
            + self.w_bce * loss_bce
            + self.w_bd * loss_bd
        )
        return total
