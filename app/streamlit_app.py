"""
NeuroScan — Streamlit Interface (Complete)
==========================================
Web application interface for the NeuroScan brain tumor analysis pipeline.

Features:
  - Upload 4 MRI modalities (.nii / .nii.gz)
  - Configure patient age and explainability toggle
  - Run the full 5-stage pipeline
  - View segmentation voxel stats chart
  - Download clinical report (.md) and 3D mask (.nii.gz)
  - View Grad-CAM heatmap inline
  - Clinical QA chatbot (TF-IDF, no API)

Run with:
  streamlit run app/streamlit_app.py           (from project root)
  streamlit run streamlit_app.py               (from app/ directory)
"""
import gc
import logging
import os
import shutil
import sys
import uuid
from pathlib import Path

import streamlit as st

# ── Resolve project root absolutely so paths work regardless of CWD ───────────
# app/streamlit_app.py → parent = app/ → parent = project root
_APP_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _APP_DIR.parent

# Add project root to sys.path so `from src.xxx import ...` always works
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Change CWD to project root — ensures all relative paths in pipeline resolve correctly
os.chdir(_PROJECT_ROOT)

logging.basicConfig(level=logging.INFO)

CONFIG_PATH = str(_PROJECT_ROOT / "config" / "Config.yaml")

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroScan — Brain Tumor AI Analysis",
    page_icon=":material/psychology:",
    layout="wide",
)

# ── Custom CSS — premium dark theme ──────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stage-card {
    background: linear-gradient(135deg, #1a1f2e 0%, #0d1117 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
}
.urgent-badge {
    background: linear-gradient(90deg, #ff4444, #cc0000);
    color: white; padding: 6px 18px; border-radius: 20px; font-weight: 700; font-size: 1.1rem;
}
.moderate-badge {
    background: linear-gradient(90deg, #f5a623, #e08000);
    color: white; padding: 6px 18px; border-radius: 20px; font-weight: 700; font-size: 1.1rem;
}
.routine-badge {
    background: linear-gradient(90deg, #27ae60, #1e8449);
    color: white; padding: 6px 18px; border-radius: 20px; font-weight: 700; font-size: 1.1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🧠 NeuroScan")
st.markdown(
    "**AI Clinical Decision Support System for Brain Tumor MRI Analysis**  \n"
    "`Stage 1: 3D Segmentation` → `Stage 2: Grade Prediction` → "
    "`Stage 3: Survival Risk` → `Stage 4: Priority Score` → `Stage 5: Explainability & Report`"
)
st.divider()

# ── Sidebar — Patient & Pipeline Settings ────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Pipeline Settings")
    patient_age = st.number_input(
        "Patient Age (years)",
        min_value=1, max_value=100, value=55, step=1,
        help="Used by the survival risk model (Stage 3).",
    )
    st.divider()
    enable_explainability = st.checkbox(
        "Enable Explainability (SHAP + Grad-CAM)",
        value=False,
        help="Adds ~60–90s on CPU. Runs SHAP TreeExplainer (grade), "
             "SHAP KernelExplainer (risk), and Grad-CAM heatmap.",
    )
    st.divider()
    st.caption("**NeuroScan v1.0** | 5-Stage Pipeline")
    st.caption("Models: XGBoost (AUC 0.92) | RSF (C-Index 0.71)")
    st.caption("Training: TCGA + BraTS 2024 datasets")

# ── File Upload ───────────────────────────────────────────────────────────────
st.subheader("📂 Upload MRI Scans (.nii or .nii.gz)")
st.caption("Upload all 4 MRI sequences for the patient to run 3D segmentation, radiomic feature extraction, and ML predictions.")

col1, col2, col3, col4 = st.columns(4)
with col1:
    t1_file = st.file_uploader("T1 (t1n)", type=["nii", "gz"], key="t1")
with col2:
    t1ce_file = st.file_uploader("T1ce / T1c (t1c)", type=["nii", "gz"], key="t1ce")
with col3:
    t2_file = st.file_uploader("T2 (t2w)", type=["nii", "gz"], key="t2")
with col4:
    flair_file = st.file_uploader("FLAIR (t2f)", type=["nii", "gz"], key="flair")

# Show upload status
uploaded_count = sum(1 for f in [t1_file, t1ce_file, t2_file, flair_file] if f is not None)
if uploaded_count > 0:
    st.info(f"✅ {uploaded_count}/4 MRI sequences uploaded.", icon=":material/upload_file:")

# ── Run pipeline ─────────────────────────────────────────────────────────────
st.divider()
run_btn = st.button(
    "🚀 Run NeuroScan Pipeline",
    type="primary",
    use_container_width=True,
    disabled=(uploaded_count < 4),
)

if uploaded_count < 4 and uploaded_count > 0:
    st.warning("Please upload all 4 MRI modalities to run the pipeline.")

if run_btn:
    if not all([t1_file, t1ce_file, t2_file, flair_file]):
        st.error("Please upload all four MRI modalities before running.", icon=":material/warning:")
        st.stop()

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

        # Derive patient ID from filename
        stem = Path(t1_file.name).name.replace(".nii.gz", "").replace(".nii", "")
        for suffix in ["-t1n", "-t1c", "-t1", "_t1n", "_t1c", "_t1"]:
            if suffix in stem:
                stem = stem.split(suffix)[0]
                break
        resolved_pid = stem if stem else "Patient_Scan"

        # ── Progress display ──────────────────────────────────────────────────
        progress_bar = st.progress(0, text="Initializing pipeline...")
        status_area = st.empty()

        stage_labels = [
            (0.15, "Stage 1: Loading SegResNet model..."),
            (0.30, "Stage 1: Running 3D segmentation + MC Dropout uncertainty..."),
            (0.45, "Stage 2: Predicting tumor grade (XGBoost)..."),
            (0.60, "Stage 3: Predicting survival risk (RSF)..."),
            (0.75, "Stage 4: Computing surgical priority score (Atlas lookup)..."),
            (0.90, "Stage 5: Running explainability + generating report..."),
            (1.00, "Complete!"),
        ]

        for pct, label in stage_labels[:1]:
            progress_bar.progress(pct, text=label)

        from src.pipeline import run_pipeline

        # Run pipeline with progress updates in a callback-friendly way
        progress_bar.progress(0.15, text="Stage 1: 3D Segmentation running...")
        report_path = run_pipeline(
            scan_paths=scan_paths,
            patient_id=resolved_pid,
            patient_age=float(patient_age),
            config_path=CONFIG_PATH,
            output_dir="reports",
            skip_explainability=not enable_explainability,
        )
        progress_bar.progress(1.0, text="✅ Pipeline complete!")

        report_text = Path(report_path).read_text(encoding="utf-8")

        # Check for output files
        masks_dir = Path("segmented_masks")
        mask_file = masks_dir / f"mask_{resolved_pid}.nii.gz"

        # Check for Grad-CAM
        gradcam_dir = Path("reports/gradcam")
        gradcam_pngs = list(gradcam_dir.glob(f"gradcam_{resolved_pid}_*.png")) if gradcam_dir.exists() else []

        st.success(
            f"✅ Pipeline complete for **{resolved_pid}**! Report ready.",
            icon=":material/check_circle:",
        )
        st.divider()

        # ── Results Dashboard ────────────────────────────────────────────────
        st.subheader("📊 Pipeline Results")

        # Parse key metrics from report for display cards
        import re
        def _extract(pattern, text, default="N/A"):
            m = re.search(pattern, text)
            return m.group(1) if m else default

        grade_val = _extract(r"\*\*Predicted Tumor Grade\*\*.*?\*\*(.*?)\*\*", report_text)
        gbm_pct = _extract(r"P\(GBM\) Confidence.*?\*\*([\d.]+%)\*\*", report_text)
        risk_val = _extract(r"Prognostic Risk Score.*?\*\*([\d.]+\s*/\s*100)\*\*", report_text)
        surv_val = _extract(r"1-Year Survival Probability.*?\*\*([\d.]+%)\*\*", report_text)
        priority_val = _extract(r"Priority Score.*?\*\*([\d.]+\s*/\s*100)\*\*", report_text)
        tier_val = _extract(r"Priority Tier.*?\*\*(.*?)\*\*", report_text)

        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("🧬 Grade", grade_val, help="Histological tumor grade prediction (XGBoost)")
        mc2.metric("📈 P(GBM)", gbm_pct, help="Probability of high-grade GBM")
        mc3.metric("⚠️ Risk Score", risk_val, help="Prognostic risk (RSF, 0-100)")
        mc4.metric("🫀 1-yr Survival", surv_val, help="Estimated 1-year survival probability")
        mc5.metric("🏥 Priority", tier_val, help="Surgical priority tier")

        st.divider()

        # ── Voxel Count Chart ────────────────────────────────────────────────
        # Extract voxel table from report
        voxel_section = re.search(
            r"### Tumor Sub-region Voxel Breakdown\n\n.*?\n(.*?)(?=\n>|\n---|\Z)",
            report_text,
            re.DOTALL,
        )
        if voxel_section:
            try:
                import pandas as pd
                rows = []
                for line in voxel_section.group(1).strip().splitlines():
                    if line.startswith("- **"):
                        parts = [p.strip() for p in line.split("|")]
                        if len(parts) >= 3:
                            region = parts[0].replace("- **", "").replace("**", "").strip()
                            count = int(parts[1].replace(",", "").strip())
                            rows.append({"Sub-region": region, "Voxels": count})
                if rows:
                    df_voxels = pd.DataFrame(rows)
                    df_voxels = df_voxels[df_voxels["Sub-region"] != "Background"]
                    if not df_voxels.empty:
                        st.subheader("🔬 Tumor Sub-region Voxel Counts")
                        st.bar_chart(df_voxels.set_index("Sub-region")["Voxels"])
            except Exception:
                pass

        # ── Grad-CAM Heatmap ────────────────────────────────────────────────
        if gradcam_pngs:
            st.divider()
            st.subheader("🔥 Grad-CAM Spatial Attention Heatmap")
            st.caption(
                "Highlights spatial regions of the MRI that most influenced the segmentation model's "
                "prediction for the Enhancing Tumor (ET) sub-region."
            )
            st.image(str(gradcam_pngs[-1]), use_container_width=True)
        elif enable_explainability:
            st.info(
                "Grad-CAM was enabled but could not be generated for this model configuration. "
                "Install `pip install grad-cam` if not already installed.",
                icon="ℹ️",
            )

        st.divider()

        # ── Download Actions ─────────────────────────────────────────────────
        st.subheader("📥 Export & Downloads")
        dcol1, dcol2 = st.columns(2)
        with dcol1:
            st.download_button(
                label="📄 Download Clinical Report (.md)",
                data=report_text,
                file_name=Path(report_path).name,
                mime="text/markdown",
                use_container_width=True,
            )
        with dcol2:
            if mask_file.exists():
                st.download_button(
                    label="🗂️ Download 3D Segmented Mask (.nii.gz)",
                    data=mask_file.read_bytes(),
                    file_name=mask_file.name,
                    mime="application/gzip",
                    help="Open in ITK-SNAP or 3D Slicer for 3D visualization.",
                    use_container_width=True,
                )

        st.divider()

        # ── Clinical Report Preview ──────────────────────────────────────────
        st.subheader("📋 Generated Clinical Report")
        with st.expander("View Full Report", expanded=True):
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

# ── Clinical QA Chatbot ───────────────────────────────────────────────────────
st.divider()
st.subheader("💬 Clinical QA Assistant")
st.caption(
    "Ask a clinical question about the NeuroScan results. "
    "Answers are matched offline using TF-IDF — no internet required."
)

with st.form("qa_form", clear_on_submit=False):
    qa_query = st.text_input(
        "Your question:",
        placeholder="e.g. What does an Urgent priority score mean? What is GBM?",
        label_visibility="collapsed",
    )
    qa_submit = st.form_submit_button("Ask", use_container_width=True)

if qa_submit and qa_query.strip():
    try:
        from src.stage7_report.qa_matcher import answer_question
        answer = answer_question(qa_query.strip(), config_path=CONFIG_PATH)
        st.info(f"**Answer:** {answer}", icon="🩺")
    except Exception as qa_err:
        st.warning(f"QA system error: {qa_err}")
elif qa_submit:
    st.warning("Please enter a question first.")
