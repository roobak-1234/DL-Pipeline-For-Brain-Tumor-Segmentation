---
title: NeuroScan
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.35.0
app_file: app/streamlit_app.py
pinned: false
---

# NeuroScan

> **Final-Year Academic Project** — Deep learning + classical ML pipeline
> for brain tumor MRI analysis: segmentation → grade prediction → risk prediction
> → priority scoring → explainability → clinical report.

---

## Project Structure

```
NeuroScan/
├── .venv/                          ← virtual environment (gitignored)
├── requirements.txt
├── config/
│   ├── config.yaml                 ← all paths, thresholds, hyperparameters
│   └── pyradiomics_params.yaml
├── data/
│   ├── raw/                        ← MRI scans (gitignored, never committed)
│   └── processed/                  ← extracted features CSV (gitignored)
├── models/                         ← trained weights (gitignored)
├── src/
│   ├── stage1_segmentation/        ← MONAI/nnU-Net inference + MC Dropout
│   ├── stage2_feature_extraction/  ← PyRadiomics wrapper
│   ├── stage3_grade_prediction/    ← XGBoost grade classifier
│   ├── stage4_risk_prediction/     ← Random Survival Forest
│   ├── stage5_priority_score/      ← rule-based scoring + nilearn atlas
│   ├── stage6_explainability/      ← Grad-CAM + SHAP
│   ├── stage7_report/              ← Jinja2 report + TF-IDF QA
│   └── pipeline.py                 ← end-to-end orchestrator
├── app/
│   └── streamlit_app.py            ← doctor-facing UI
├── tests/                          ← pytest unit + integration tests
├── notebooks/                      ← exploration & stage demos
└── docs/
```

---

## Quick Start

### 1. Environment Setup

```powershell
# From project root (neuropriority/)
python -m venv .venv
# If ExecutionPolicy blocks this, run first:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

> **Note:** `torch` is installed as CPU-only. For GPU training on Colab, replace the
> torch line in requirements.txt with the CUDA build from https://pytorch.org.

### 3. Configure Paths

Edit `config/config.yaml` to set your data paths. Never hard-code paths in source files.

### 4. Run the Pipeline

```python
from src.pipeline import run_pipeline

report = run_pipeline(
    scan_paths={
        "t1":    "data/raw/brats2024/BraTS001/t1.nii.gz",
        "t1ce":  "data/raw/brats2024/BraTS001/t1ce.nii.gz",
        "t2":    "data/raw/brats2024/BraTS001/t2.nii.gz",
        "flair": "data/raw/brats2024/BraTS001/flair.nii.gz",
    },
    patient_id="BraTS001",
)
print(f"Report saved: {report}")
```

### 5. Launch the Streamlit Demo

```powershell
streamlit run app/streamlit_app.py
```

### 6. Run Tests

```powershell
pytest tests/ -v
```

---

## Build Order (Stage-by-Stage)

| Stage | Module | What it does |
|-------|--------|-------------|
| 1 | `stage1_segmentation` | MONAI BraTS model → tumor mask + MC Dropout uncertainty |
| 2 | `stage2_feature_extraction` | PyRadiomics → radiomic feature vector |
| 3 | `stage3_grade_prediction` | XGBoost → LGG / GBM grade + probability |
| 4 | `stage4_risk_prediction` | Random Survival Forest → risk score + 1-yr survival |
| 5 | `stage5_priority_score` | Rule-based scoring + nilearn atlas → Urgent/Moderate/Routine |
| 6 | `stage6_explainability` | Grad-CAM (CNN) + SHAP (XGBoost) |
| 7 | `stage7_report` | Jinja2 Markdown report + TF-IDF QA (no API calls) |

---

## Datasets Required

| Dataset | Purpose | Source |
|---------|---------|--------|
| BraTS 2024 | Segmentation training/inference | [Synapse](https://www.synapse.org/) |
| TCGA-GBM | Grade model (GBM labels) | [TCIA](https://www.cancerimagingarchive.net/) |
| TCGA-LGG | Grade model (LGG labels) | [TCIA](https://www.cancerimagingarchive.net/) |
| BraTS Survival | Risk model (OS in days) | [Synapse](https://www.synapse.org/) |

> **[WARNING]** Never commit raw MRI data or patient records to version control.

---

## Important Constraints

- **No external API calls** in Stage 7 (report/QA). Fully template + rule-based.
- **No hard-coded paths** — all paths read from `config/config.yaml`.
- **No global pip installs** — always activate `.venv` first.
- **Honest evaluation** — k-fold CV results are reported as mean ± std, never cherry-picked.

---

## Python Version

Python 3.10.x (3.10 or 3.11 are both supported by MONAI and nnU-Net v2).

---

*Academic project — not for clinical use.*
