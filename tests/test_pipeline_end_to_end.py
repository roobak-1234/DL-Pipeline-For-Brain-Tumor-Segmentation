"""
Tests — End-to-End Pipeline (Integration Test)
================================================
Runs a minimal mock pipeline to verify all stages connect correctly
and a report is produced without errors.

Uses mock/patch to avoid requiring real MRI data, real models, or
network access. The test validates the wiring, not the ML accuracy.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


MOCK_SCAN_PATHS = {
    "t1":    "data/raw/brats2024/BraTS001/BraTS001_t1.nii.gz",
    "t1ce":  "data/raw/brats2024/BraTS001/BraTS001_t1ce.nii.gz",
    "t2":    "data/raw/brats2024/BraTS001/BraTS001_t2.nii.gz",
    "flair": "data/raw/brats2024/BraTS001/BraTS001_flair.nii.gz",
}
PATIENT_ID = "BraTS001"


@pytest.fixture
def mock_pipeline_dependencies():
    """Patch all heavy dependencies so the test runs without data or GPU."""
    import torch
    import numpy as np

    dummy_mask = np.zeros((64, 64, 64), dtype=np.uint8)
    dummy_mask[20:40, 20:40, 20:40] = 1  # synthetic tumor region
    dummy_entropy = np.random.uniform(0, 0.1, (64, 64, 64))

    with (
        patch("src.stage1_segmentation.load_pretrained.load_monai_bundle",
              return_value=MagicMock()) as mock_model,
        patch("src.stage1_segmentation.inference.run_inference",
              return_value=(dummy_mask, {"total_voxels": 64**3, "class_voxel_counts": {0: 250000, 1: 8000}})),
        patch("src.stage1_segmentation.uncertainty.mc_dropout_uncertainty",
              return_value=(dummy_mask, dummy_entropy)),
        patch("src.stage2_feature_extraction.extract_radiomics.extract_features_lightweight",
              return_value={"original_shape_VoxelVolume": 8000.0, "patient_id": PATIENT_ID}),
        patch("src.stage2_feature_extraction.extract_radiomics.extract_features",
              return_value={"original_shape_VoxelVolume": 8000.0, "patient_id": PATIENT_ID}),
        patch("src.stage3_grade_prediction.predict_grade.predict_grade",
              return_value=("GBM", 0.87)),
        patch("src.stage4_risk_prediction.predict_risk.predict_risk",
              return_value=(3.2, 0.31)),
        patch("src.stage5_priority_score.brain_atlas.mask_to_mni_centroid",
              return_value=np.array([10.0, -20.0, 5.0])),
        patch("src.stage5_priority_score.brain_atlas.lookup_atlas_region",
              return_value=("Thalamus", ["Thalamus"])),
        patch("nibabel.load") as mock_nib,
        patch("nibabel.save"),
    ):
        mock_nib.return_value.affine = np.eye(4)
        mock_nib.return_value.header = None
        mock_nib.return_value.dataobj = dummy_mask.astype(float)
        mock_nib.return_value.get_fdata.return_value = dummy_mask.astype(float)
        yield


class TestEndToEndPipeline:
    """Integration-level tests for pipeline.py wiring."""

    def test_report_file_created(self, mock_pipeline_dependencies, tmp_path):
        """Pipeline should produce a .md report file without raising."""
        from src.pipeline import run_pipeline

        report_path = run_pipeline(
            scan_paths=MOCK_SCAN_PATHS,
            patient_id=PATIENT_ID,
            config_path="config/Config.yaml",
            output_dir=str(tmp_path),
            skip_explainability=True,     # skip SHAP for speed
        )
        assert report_path.exists(), f"Report not found: {report_path}"
        assert report_path.suffix == ".md"

    def test_report_contains_patient_id(self, mock_pipeline_dependencies, tmp_path):
        from src.pipeline import run_pipeline

        report_path = run_pipeline(
            scan_paths=MOCK_SCAN_PATHS,
            patient_id=PATIENT_ID,
            config_path="config/Config.yaml",
            output_dir=str(tmp_path),
            skip_explainability=True,
        )
        content = report_path.read_text(encoding="utf-8")
        assert PATIENT_ID in content

    def test_report_contains_stages_1_to_3(self, mock_pipeline_dependencies, tmp_path):
        from src.pipeline import run_pipeline

        report_path = run_pipeline(
            scan_paths=MOCK_SCAN_PATHS,
            patient_id=PATIENT_ID,
            config_path="config/Config.yaml",
            output_dir=str(tmp_path),
            skip_explainability=True,
        )
        content = report_path.read_text(encoding="utf-8")
        assert "Stage 1" in content
        assert "Stage 2" in content
        assert "Stage 3" in content
