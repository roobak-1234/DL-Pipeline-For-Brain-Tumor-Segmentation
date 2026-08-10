"""
Tests — Stage 1 Segmentation 3D NIfTI Mask Export
=================================================
Tests exporting predicted 3D segmentation masks to NIfTI (.nii.gz) files.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pathlib import Path
import nibabel as nib
import numpy as np
import pytest

from src.stage1_segmentation.export_mask import save_segmentation_nifti


class TestExportMask:
    def test_save_segmentation_nifti(self, tmp_path):
        # Create a mock reference NIfTI
        ref_path = tmp_path / "ref_t1c.nii.gz"
        dummy_vol = np.zeros((32, 32, 16), dtype=np.float32)
        nib.save(nib.Nifti1Image(dummy_vol, np.eye(4)), str(ref_path))

        mask_3d = np.zeros((32, 32, 16), dtype=np.uint8)
        mask_3d[10:20, 10:20, 5:10] = 1

        out_mask_path = tmp_path / "segmented_masks" / "mask_test.nii.gz"
        saved = save_segmentation_nifti(mask_3d, ref_path, out_mask_path)
        assert saved.exists()

        loaded = nib.load(str(saved))
        assert loaded.shape == (32, 32, 16)
        assert np.array_equal(loaded.affine, np.eye(4))
        assert np.count_nonzero(loaded.get_fdata() == 1) == 10 * 10 * 5
