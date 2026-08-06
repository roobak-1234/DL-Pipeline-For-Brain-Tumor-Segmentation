"""
Stage 1 — Segmentation Inference
=================================
Runs the loaded segmentation model on a single NIfTI scan and returns
the predicted tumor mask as a numpy array.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    Spacingd,
    ToTensord,
)

logger = logging.getLogger(__name__)

# BraTS 2024 modality suffixes in NIfTI filenames
# t1n=T1 native, t1c=T1 contrast, t2w=T2, t2f=T2 FLAIR
MODALITIES_2024 = ["t1n", "t1c", "t2w", "t2f"]
# Internal keys used by MONAI transforms
MODALITY_KEYS  = ["t1",  "t1c", "t2",  "flair"]


def brats2024_scan_paths(patient_dir: str | Path) -> dict[str, str]:
    """
    Auto-discover the 4 NIfTI files for a BraTS 2024 patient folder.

    Parameters
    ----------
    patient_dir : path to the patient folder (e.g. data/raw/brats2024/BraTS-GLI-02062-100)

    Returns
    -------
    dict with keys matching MODALITY_KEYS: {'t1': '...t1n.nii', 't1c': '...t1c.nii', ...}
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
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_preprocessing_transforms() -> Compose:
    """
    Build the standard BraTS pre-processing pipeline.
    Input: dict with keys matching MODALITY_KEYS pointing to NIfTI paths.
    Output: preprocessed dict with tensors per modality, normalised channel-wise.
    """
    return Compose(
        [
            LoadImaged(keys=MODALITY_KEYS, image_only=True, dtype=np.float32),
            EnsureChannelFirstd(keys=MODALITY_KEYS),
            Orientationd(keys=MODALITY_KEYS, axcodes="RAS"),
            Spacingd(
                keys=MODALITY_KEYS,
                pixdim=(1.0, 1.0, 1.0),
                mode="bilinear",
            ),
            NormalizeIntensityd(keys=MODALITY_KEYS, nonzero=True, channel_wise=True),
            ToTensord(keys=MODALITY_KEYS),
        ]
    )


def run_inference(
    model: torch.nn.Module,
    scan_paths: dict[str, str],
    config_path: str = "config/config.yaml",
) -> Tuple[np.ndarray, dict]:
    """
    Run segmentation inference on one multi-modal BraTS scan.

    Parameters
    ----------
    model : torch.nn.Module
        Loaded, eval-mode segmentation network.
    scan_paths : dict
        Keys are MODALITY_KEYS ('t1', 't1c', 't2', 'flair'),
        values are absolute paths — use brats2024_scan_paths() to build this dict.
    config_path : str
        Path to config.yaml.

    Returns
    -------
    mask : np.ndarray  shape (H, W, D)  — integer class labels (0=BG, 1=TC, 2=WT, 3=ET)
    meta  : dict       — volume stats (total voxels, per-class voxel counts, spacing)
    """
    import nibabel as nib
    cfg = _load_config(config_path)
    device = torch.device(cfg["segmentation"].get("device", "cpu"))

    # Load 4 modalities directly as float32 to conserve RAM (subsample by 2 if needed for low-memory systems)
    mod_tensors = []
    for k in MODALITY_KEYS:
        path = scan_paths[k]
        img = nib.load(path)
        # Use dataobj array proxy to stream into float32 array
        raw_data = np.asarray(img.dataobj, dtype=np.float32)
        # Downsample spatially by 2x (shape ~91x109x91) to reduce RAM by 8x
        arr = raw_data[::2, ::2, ::2]
        del raw_data
        
        # Z-score normalization for non-zero voxels
        mask_nonzero = arr > 0
        if np.any(mask_nonzero):
            mean = float(arr[mask_nonzero].mean())
            std = float(arr[mask_nonzero].std())
            if std > 1e-8:
                arr[mask_nonzero] = (arr[mask_nonzero] - mean) / std
        mod_tensors.append(torch.from_numpy(arr))

    # Stack modalities -> (4, H, W, D), add batch dim -> (1, 4, H, W, D)
    image = torch.stack(mod_tensors, dim=0).unsqueeze(0).to(device)

    logger.info("Running inference on device=%s  image shape=%s", device, image.shape)
    with torch.no_grad():
        # Smaller roi_size + constant mode to prevent RAM OOM on CPU
        logits = sliding_window_inference(
            inputs=image,
            roi_size=(64, 64, 64),
            sw_batch_size=1,
            predictor=model,
            overlap=0.0,
            mode="constant",
        )
        pred = torch.argmax(logits, dim=1).squeeze(0)  # (H, W, D)

    mask = pred.cpu().numpy().astype(np.uint8)

    unique, counts = np.unique(mask, return_counts=True)
    meta = {
        "class_voxel_counts": dict(zip(unique.tolist(), counts.tolist())),
        "total_voxels": int(mask.size),
    }
    logger.info("Inference complete. Unique labels: %s", unique)
    return mask, meta
