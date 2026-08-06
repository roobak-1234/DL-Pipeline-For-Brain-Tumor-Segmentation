"""
NeuroPriority — Streamlit Interface
=====================================
Thin UI layer over src/pipeline.py.
Delegates processing to the 3-stage pipeline.

Run with:
  streamlit run app/streamlit_app.py
"""
import logging
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(level=logging.INFO)

CONFIG_PATH = "config/config.yaml"

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroScan — Brain Tumor AI Analysis",
    page_icon=":material/psychology:",
    layout="wide",
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("NeuroScan")
st.markdown(
    "**3-Stage Deep Learning + ML Pipeline for Brain Tumor MRI Analysis**  \n"
    "Stage 1: 3D Segmentation · Stage 2: Radiomics & Grade Prediction · Stage 3: Survival Risk Assessment"
)
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Patient Information")
    patient_id = st.text_input("Patient ID", value="PATIENT-001")
    patient_age = st.number_input("Patient Age (years)", min_value=1, max_value=120, value=55)
    st.divider()
    st.markdown("### About")
    st.markdown(
        "NeuroScan is an academic decision support system.  \n"
        "**Do not use for clinical decisions.**"
    )

# ── File upload ───────────────────────────────────────────────────────────────
st.subheader("Upload MRI Scans (.nii or .nii.gz)")
st.caption("Upload all 4 MRI sequences for the patient to run 3D segmentation, radiomic feature extraction, and ML predictions.")

col1, col2, col3, col4 = st.columns(4)
with col1:
    t1_file = st.file_uploader("T1 (t1n)", type=["nii", "gz"])
with col2:
    t1ce_file = st.file_uploader("T1ce / T1c (t1c)", type=["nii", "gz"])
with col3:
    t2_file = st.file_uploader("T2 (t2w)", type=["nii", "gz"])
with col4:
    flair_file = st.file_uploader("FLAIR (t2f)", type=["nii", "gz"])

# ── Run pipeline ─────────────────────────────────────────────────────────────
st.divider()
run_btn = st.button("Run Full Pipeline", type="primary", use_container_width=True, icon=":material/play_arrow:")

if run_btn:
    if not all([t1_file, t1ce_file, t2_file, flair_file]):
        st.error("Please upload all four MRI modalities before running.", icon=":material/warning:")
        st.stop()

    _TMP_BASE = Path(__file__).parent.parent / "tmp"
    _TMP_BASE.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(_TMP_BASE)) as tmpdir:
        scan_paths = {}
        for modality, uploaded in zip(
            ["t1", "t1c", "t2", "flair"],
            [t1_file, t1ce_file, t2_file, flair_file]
        ):
            orig_name = uploaded.name
            ext = ".nii.gz" if orig_name.endswith(".nii.gz") else ".nii"
            path = Path(tmpdir) / f"{modality}{ext}"
            path.write_bytes(uploaded.read())
            scan_paths[modality] = str(path)

        with st.spinner("Running NeuroScan 3-stage pipeline on uploaded scans..."):
            try:
                from src.pipeline import run_pipeline
                report_path = run_pipeline(
                    scan_paths=scan_paths,
                    patient_id=patient_id,
                    patient_age=float(patient_age),
                    config_path=CONFIG_PATH,
                    output_dir="reports",
                    skip_explainability=True,
                )
                report_text = Path(report_path).read_text(encoding="utf-8")

                st.success(f"Pipeline complete! Report saved to `{report_path}`", icon=":material/check_circle:")
                st.divider()

                st.subheader("Generated Clinical Report")
                st.markdown(report_text)

                st.download_button(
                    label="Download Report (Markdown)",
                    data=report_text,
                    file_name=Path(report_path).name,
                    mime="text/markdown",
                    icon=":material/download",
                )

            except Exception as exc:
                st.error(f"Pipeline failed: {exc}", icon=":material/error:")
                st.exception(exc)
