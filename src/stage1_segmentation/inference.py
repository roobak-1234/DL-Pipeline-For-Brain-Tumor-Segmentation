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

MODALITIES_2024 = ["t1c", "t1n", "t2w", "t2f"]
MODALITY_KEYS  = ["t1c", "t1",  "t2",  "flair"]


def brats2024_scan_paths(patient_dir: str | Path) -> dict[str, str]:
    """
    Auto-discover the 4 NIfTI files for a BraTS 2024 patient folder.
    Returns mapping in MONAI bundle expected channel order: [t1c, t1, t2, flair].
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


def _resolve_modality_path(scan_paths: dict[str, str], mod_key: str) -> str:
    """Safely resolve modality file path supporting alternate naming conventions."""
    aliases = {
        "t1c": ["t1c", "t1ce", "t1_ce", "t1c_path"],
        "t1": ["t1", "t1n", "t1_path"],
        "t2": ["t2", "t2w", "t2_path"],
        "flair": ["flair", "t2f", "t2_flair", "flair_path"],
    }
    for alias in aliases.get(mod_key, [mod_key]):
        if alias in scan_paths and scan_paths[alias]:
            return scan_paths[alias]
    raise KeyError(f"Modality '{mod_key}' not found in scan_paths keys: {list(scan_paths.keys())}")


def run_inference(
    model: torch.nn.Module,
    scan_paths: dict[str, str],
    config_path: str = "config/config.yaml",
) -> Tuple[np.ndarray, dict]:
    """
    Run high-precision 3D segmentation inference on multi-modal BraTS scan.
    Processes input in MONAI bundle channel order [T1c, T1, T2, FLAIR] at native resolution.
    """
    import nibabel as nib
    from src.utils_device import get_device

    device = get_device(config_path)
    model.eval()

    # Load 4 modalities in MONAI expected order: [0: T1c, 1: T1, 2: T2, 3: FLAIR]
    mod_order = ["t1c", "t1", "t2", "flair"]
    mod_tensors = []

    for k in mod_order:
        path = _resolve_modality_path(scan_paths, k)
        img = nib.load(path)
        arr = np.asarray(img.dataobj, dtype=np.float32)

        # Standard non-zero Z-score normalization per channel
        mask_nonzero = arr > 0
        if np.any(mask_nonzero):
            mean = float(arr[mask_nonzero].mean())
            std = float(arr[mask_nonzero].std())
            if std > 1e-8:
                arr[mask_nonzero] = (arr[mask_nonzero] - mean) / std
        mod_tensors.append(torch.from_numpy(arr))

    # Stack modalities -> (1, 4, H, W, D)
    image = torch.stack(mod_tensors, dim=0).unsqueeze(0).to(device)

    logger.info("Running 3D SegResNet inference on device=%s | input shape=%s", device, image.shape)

    # Use PyTorch inference_mode with sliding window inference at native resolution
    with torch.inference_mode():
        use_amp = device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = sliding_window_inference(
                inputs=image,
                roi_size=(128, 128, 128),
                sw_batch_size=2 if device.type == "cuda" else 1,
                predictor=model,
                overlap=0.25,
                mode="gaussian",
            )
            probs = torch.sigmoid(logits).squeeze(0)  # Shape: (3, H, W, D)

    # Subregion channel thresholding (multi-label sigmoid > 0.5):
    # Channel 0: TC (Tumor Core: NCR/NET + ET)
    # Channel 1: WT (Whole Tumor: ED + NCR/NET + ET)
    # Channel 2: ET (Enhancing Tumor)
    tc = probs[0] > 0.5
    wt = probs[1] > 0.5
    et = probs[2] > 0.5

    # Reconstruct standard BraTS anatomical multi-class labels:
    # 0: Background
    # 2: Peritumoral Edema (ED = WT \ TC)
    # 1: Necrotic / Non-enhancing tumor core (NCR/NET = TC \ ET)
    # 4: Enhancing Tumor (ET)
    pred_mask = torch.zeros(probs.shape[1:], dtype=torch.uint8, device=probs.device)
    pred_mask[wt] = 2
    pred_mask[tc] = 1
    pred_mask[et] = 4

    mask = pred_mask.cpu().numpy().astype(np.uint8)

    # Immediate memory cleanup
    del image, logits, probs, pred_mask, mod_tensors
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    unique, counts = np.unique(mask, return_counts=True)
    meta = {
        "class_voxel_counts": dict(zip(unique.tolist(), counts.tolist())),
        "total_voxels": int(mask.size),
    }
    logger.info("Inference complete. Unique labels: %s, Counts: %s", unique.tolist(), counts.tolist())
    return mask, meta

