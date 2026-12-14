"""
Tests — Device Selection Utility
=================================
Tests GPU detection with CPU default fallback logic.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import patch
import torch
import pytest
from src.utils_device import get_device


class TestDeviceSelection:
    """Test device selection logic for CPU default and GPU detection."""

    def test_default_cpu_when_no_gpu(self):
        """Should return CPU device when torch.cuda.is_available() is False."""
        with patch("torch.cuda.is_available", return_value=False):
            device = get_device("config/Config.yaml")
            assert device.type == "cpu"

    def test_gpu_selected_when_available(self):
        """Should return CUDA device when torch.cuda.is_available() is True."""
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_name", return_value="NVIDIA RTX Mock"),
        ):
            device = get_device("config/Config.yaml")
            assert device.type == "cuda"

    def test_forced_cuda_fallback_if_cuda_unavailable(self):
        """If cuda is explicitly requested in config but unavailable, fall back to cpu safely."""
        with patch("torch.cuda.is_available", return_value=False):
            with patch("src.utils_device._load_config", return_value={"segmentation": {"device": "cuda"}}):
                device = get_device("config/Config.yaml")
                assert device.type == "cpu"
