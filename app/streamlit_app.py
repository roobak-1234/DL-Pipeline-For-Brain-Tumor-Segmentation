"""
NeuroScan — Streamlit Interface
===============================
Web application interface for the NeuroScan brain tumor analysis pipeline.

Run with:
  streamlit run app/streamlit_app.py
"""
import logging
import os
import sys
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
    "**Deep Learning & Radiomics Clinical Decision Support System**  \n"
    "• **Stage 1:** 3D Brain Tumor Multi-Class Segmentation (MONAI SegResNet)  \n"
    "• **Stage 2:** Radiomics & Histological Grade Prediction (XGBoost)  \n"
    "• **Stage 3:** Survival Risk & Prognosis Assessment (Random Survival Forest)"
)
st.divider()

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
run_btn = st.button("Run Pipeline", type="primary", use_container_width=True, icon=":material/play_arrow:")

if run_btn:
    if not all([t1_file, t1ce_file, t2_file, flair_file]):
        st.error("Please upload all four MRI modalities before running.", icon=":material/warning:")
        st.stop()

    import gc
    import shutil
    import uuid

    _TMP_BASE = Path(__file__).parent.parent / "tmp" / "uploads"
    _TMP_BASE.mkdir(parents=True, exist_ok=True)
    tmpdir = _TMP_BASE / f"run_{uuid.uuid4().hex[:8]}"
    tmpdir.mkdir(parents=True, exist_ok=True)

    try:
        scan_paths = {}
        for modality, uploaded in zip(
            ["t1", "t1c", "t2", "flair"],
            [t1_file, t1ce_file, t2_file, flair_file]
        ):
            orig_name = uploaded.name
            ext = ".nii.gz" if orig_name.endswith(".nii.gz") else ".nii"
            path = tmpdir / f"{modality}{ext}"
            path.write_bytes(uploaded.read())
            scan_paths[modality] = str(path)

        with st.spinner("Running NeuroScan pipeline on uploaded scans..."):
            # Automatically derive clean patient ID from uploaded filename
            stem = Path(t1_file.name).name.replace(".nii.gz", "").replace(".nii", "")
            for suffix in ["-t1n", "-t1c", "-t1", "_t1n", "_t1c", "_t1"]:
                if suffix in stem:
                    stem = stem.split(suffix)[0]
                    break
            resolved_pid = stem if stem else "Patient_Scan"

            from src.pipeline import run_pipeline
            report_path = run_pipeline(
                scan_paths=scan_paths,
                patient_id=resolved_pid,
                patient_age=55.0,
                config_path=CONFIG_PATH,
                output_dir="reports",
                skip_explainability=True,
            )
            report_text = Path(report_path).read_text(encoding="utf-8")

            masks_dir = Path("segmented_masks")
            mask_file = masks_dir / f"mask_{resolved_pid}.nii.gz"

            st.success(f"Pipeline complete! Report saved to `{report_path}` and 3D Mask saved to `{masks_dir}/`", icon=":material/check_circle:")
            st.divider()

            # ── Download Actions ─────────────────────────────────────────
            st.markdown("### Export & Downloads")
            dcol1, dcol2 = st.columns(2)
            with dcol1:
                st.download_button(
                    label="Download Clinical Report (.md)",
                    data=report_text,
                    file_name=Path(report_path).name,
                    mime="text/markdown",
                    icon=":material/description:",
                    use_container_width=True,
                )
            with dcol2:
                if mask_file.exists():
                    st.download_button(
                        label="Download 3D Segmented Mask (.nii.gz)",
                        data=mask_file.read_bytes(),
                        file_name=mask_file.name,
                        mime="application/gzip",
                        icon=":material/medical_services:",
                        help="Stored in segmented_masks/ folder. Can be opened in ITK-SNAP or 3D Slicer.",
                        use_container_width=True,
                    )

            st.divider()
            st.subheader("Generated Clinical Report")
            st.markdown(report_text)

    except Exception as exc:
        st.error(f"Pipeline failed: {exc}", icon=":material/error:")
        st.exception(exc)
    finally:
        gc.collect()
        try:
            shutil.rmtree(tmpdir, ignore_errors=True)
        except Exception:
            pass
