"""
Stage 1 — Segmentation Inference (Optimized)
==============================================
Runs high-performance 3D segmentation inference on NIfTI scans using PyTorch inference_mode,
automatic memory recycling, and MONAI sliding window inference.
"""
from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference

logger = logging.getLogger(__name__)

MODALITIES_2024 = ["t1n", "t1c", "t2w", "t2f"]
MODALITY_KEYS  = ["t1",  "t1c", "t2",  "flair"]


def brats2024_scan_paths(patient_dir: str | Path) -> dict[str, str]:
    """
    Auto-discover the 4 NIfTI files for a BraTS 2024 patient folder.
    """
    patient_dir = Path(patient_dir)
    mapping: dict[str, str] = {}
    for suffix, key in zip(MODALITIES_2024, MODALITY_KEYS):
        matches = list(patient_dir.glob(f"*-{suffix}.nii*"))
        if not matches:
            raise FileNotFoundError(
                f"Missing {suffix} modality in {patient_dir}. "
                f"Expected file matching *-{suffix}.nii or *-{suffix}.nii.gz"
            )
        mapping[key] = str(matches[0])
    return mapping


def _load_config(config_path: str = "config/config.yaml") -> dict:
    if not Path(config_path).exists():
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_inference(
    model: torch.nn.Module,
    scan_paths: dict[str, str],
    config_path: str = "config/config.yaml",
) -> Tuple[np.ndarray, dict]:
    """
    Run optimized segmentation inference on multi-modal BraTS scan.
    """
    import nibabel as nib
    from src.utils_device import get_device

    device = get_device(config_path)
    model.eval()

    # Load 4 modalities directly as float32 to conserve RAM
    orig_shape = None
    mod_tensors = []
    for k in MODALITY_KEYS:
        path = scan_paths[k]
        img = nib.load(path)
        raw_data = np.asarray(img.dataobj, dtype=np.float32)
        if orig_shape is None:
            orig_shape = raw_data.shape
        # Downsample spatially by 2x to reduce memory requirement during SegResNet forward pass
        arr = raw_data[::2, ::2, ::2]
        del raw_data

        mask_nonzero = arr > 0
        if np.any(mask_nonzero):
            mean = float(arr[mask_nonzero].mean())
            std = float(arr[mask_nonzero].std())
            if std > 1e-8:
                arr[mask_nonzero] = (arr[mask_nonzero] - mean) / std
        mod_tensors.append(torch.from_numpy(arr))

    # Stack modalities -> (1, 4, H, W, D)
    image = torch.stack(mod_tensors, dim=0).unsqueeze(0).to(device)

    logger.info("Running optimized inference on device=%s | downsampled shape=%s | original shape=%s", device, image.shape, orig_shape)

    # Use PyTorch inference_mode for maximum speed & lowest VRAM/RAM overhead
    with torch.inference_mode():
        use_amp = device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = sliding_window_inference(
                inputs=image,
                roi_size=(64, 64, 64),
                sw_batch_size=2 if device.type == "cuda" else 1,
                predictor=model,
                overlap=0.25,
                mode="gaussian",
            )
            pred = torch.argmax(logits, dim=1).squeeze(0)

    mask = pred.cpu().numpy().astype(np.uint8)

    # Immediate memory cleanup
    del image, logits, pred, mod_tensors
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # Restore mask to full resolution matching original NIfTI grid
    if orig_shape is not None and mask.shape != orig_shape:
        from scipy.ndimage import zoom
        zoom_factors = [orig_dim / mask_dim for orig_dim, mask_dim in zip(orig_shape, mask.shape)]
        mask = zoom(mask, zoom_factors, order=0).astype(np.uint8)
        logger.info("Restored mask to full resolution: %s", mask.shape)

    unique, counts = np.unique(mask, return_counts=True)
    meta = {
        "class_voxel_counts": dict(zip(unique.tolist(), counts.tolist())),
        "total_voxels": int(mask.size),
    }
    logger.info("Inference complete. Unique labels: %s", unique)
    return mask, meta
