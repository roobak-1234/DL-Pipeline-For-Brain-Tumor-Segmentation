"""
Tests — Stage 1 Segmentation (Unit Stubs)
==========================================
Tests the preprocessing pipeline and uncertainty output shape/type.
Actual model loading requires MONAI bundle download — mark those as
integration tests and skip in CI if network/model not available.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import torch


class TestMCDropoutUncertainty:
    """Test MC Dropout uncertainty output properties without requiring a real model."""

    def _make_dummy_model(self, n_classes: int = 4):
        """Tiny 3-D conv model with Dropout for testing."""
        class DummySegModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.drop = torch.nn.Dropout3d(p=0.5)
                self.conv = torch.nn.Conv3d(4, n_classes, kernel_size=1)

            def forward(self, x):
                return self.conv(self.drop(x))

        return DummySegModel()

    def test_entropy_map_shape(self):
        from src.stage1_segmentation.uncertainty import mc_dropout_uncertainty

        model = self._make_dummy_model()
        # (1, 4, 16, 16, 16) — small volume for speed
        image = torch.randn(1, 4, 16, 16, 16)
        mean_pred, entropy_map = mc_dropout_uncertainty(
            model, image, config_path="config/config.yaml"
        )
        assert mean_pred.shape == (16, 16, 16), "Mean prediction shape mismatch"
        assert entropy_map.shape == (16, 16, 16), "Entropy map shape mismatch"

    def test_entropy_non_negative(self):
        from src.stage1_segmentation.uncertainty import mc_dropout_uncertainty

        model = self._make_dummy_model()
        image = torch.randn(1, 4, 8, 8, 8)
        _, entropy_map = mc_dropout_uncertainty(model, image, config_path="config/config.yaml")
        assert np.all(entropy_map >= 0), "Entropy should be non-negative"

    def test_mean_pred_valid_labels(self):
        from src.stage1_segmentation.uncertainty import mc_dropout_uncertainty

        n_classes = 4
        model = self._make_dummy_model(n_classes)
        image = torch.randn(1, 4, 8, 8, 8)
        mean_pred, _ = mc_dropout_uncertainty(model, image, config_path="config/config.yaml")
        assert np.all(mean_pred >= 0) and np.all(mean_pred < n_classes)


class TestBoundaryLoss:
    """Test boundary loss computation."""

    def test_loss_returns_scalar(self):
        from src.stage1_segmentation.boundary_loss import BoundaryAwareLoss

        loss_fn = BoundaryAwareLoss()
        B, C, H, W, D = 1, 4, 8, 8, 8
        logits = torch.randn(B, C, H, W, D)
        targets = torch.zeros(B, 1, H, W, D, dtype=torch.long)

        loss = loss_fn(logits, targets)
        assert loss.ndim == 0, "Loss should be a scalar"
        assert loss.item() >= 0

    def test_loss_with_dist_maps(self):
        from src.stage1_segmentation.boundary_loss import BoundaryAwareLoss

        loss_fn = BoundaryAwareLoss(w_bd=0.2)
        B, C, H, W, D = 1, 4, 8, 8, 8
        logits = torch.randn(B, C, H, W, D)
        targets = torch.zeros(B, 1, H, W, D, dtype=torch.long)
        dist_maps = torch.rand(B, C, H, W, D)

        loss = loss_fn(logits, targets, dist_maps)
        assert torch.isfinite(loss)
