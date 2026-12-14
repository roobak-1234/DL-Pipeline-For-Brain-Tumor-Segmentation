---
title: NeuroScan
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.61.0
app_file: app/streamlit_app.py
pinned: false
---

# NeuroScan

An offline pipeline that turns a four-sequence brain MRI (T1, T1ce, T2, FLAIR) into a tumour
segmentation, tumour grade, survival risk, a surgical priority score and an explained clinical report.

*Final-year project, Dept. of AI & DS, Sri Krishna College of Engineering and Technology.
Academic work only — not for clinical use.*

---

## Pipeline

| Stage | Folder | What it does |
|---|---|---|
| 1 | `src/stage1_segmentation` | MONAI SegResNet (pretrained BraTS bundle), 128³ sliding window; MC Dropout entropy flags uncertain masks for manual review |
| 2 | `src/stage2_feature_extraction` | PyRadiomics: 1,069 shape, intensity, LoG and wavelet features per tumour |
| 3 | `src/stage3_grade_prediction` | XGBoost: GBM vs LGG with probability |
| 4 | `src/stage4_risk_prediction` | Random Survival Forest: relative survival-risk score |
| 5 | `src/stage5_priority_score` | Rules: grade 35 + risk 35 + location 30 (Harvard-Oxford atlas); GBM never below 50; Urgent ≥ 80, Moderate ≥ 50, else Routine |
| 6 | `src/stage6_explainability` | Grad-CAM for the segmenter, SHAP for the grade and risk models |
| 7 | `src/stage7_report` | Jinja2 Markdown report and offline TF-IDF Q&A |

`src/pipeline.py` runs all stages; `app/streamlit_app.py` is the web interface.
All settings (paths, weights, thresholds) are in `config/Config.yaml`.

## Results

| Task | Data | Result |
|---|---|---|
| Segmentation (Dice) | 38 BraTS 2024 post-treatment patients | WT 0.781 · TC 0.445 · ET 0.577 |
| Grade (ROC-AUC) | 33 patients / 160 scans, patient-grouped 5-fold CV | 0.914 ± 0.089 (age-only baseline 0.767) |
| Survival (C-index) | 1,899 patients | RSF 0.709 · gradient-boosted 0.715 |

Figures are in [`docs/figures/`](docs/figures); per-case numbers are in `reports/*.csv`.
Full write-up: [`docs/Project_Report_Draft.md`](docs/Project_Report_Draft.md).

---

## Setup

Needs **Python 3.10** and about 3 GB of disk space. Trained models are included in the repo,
so no training or dataset download is needed to run the app.

```bash
git clone https://github.com/roobak-1234/DL-Pipeline-For-Brain-Tumor-Segmentation.git
cd DL-Pipeline-For-Brain-Tumor-Segmentation
python -m venv .venv
```

Activate it — Windows: `.venv\Scripts\activate` · Linux/macOS: `source .venv/bin/activate`. Then:

```bash
python -m pip install --upgrade pip
pip install numpy==2.2.6
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install pyradiomics==3.0.1 --no-build-isolation
pip install -r requirements.txt
```

- The CPU build of PyTorch is much smaller; leave out `--index-url` if you have an NVIDIA GPU.
- **Windows:** `pyradiomics` compiles a C extension, so install
  [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
  ("Desktop development with C++") first if the install fails at pyradiomics.
- **Windows:** clone into a short path such as `C:\NeuroScan`. PyTorch has very long file names, and
  a deep folder hits Windows' 260-character path limit (`WinError 206`).
- The first run downloads the Harvard-Oxford atlas (a few MB) through nilearn, so it needs internet once.

## Run

Always run commands from the repository root.

```bash
streamlit run app/streamlit_app.py      # web app: upload the four NIfTI scans
pytest -q                               # 23 tests
```

From Python:

```python
from src.pipeline import run_pipeline

report = run_pipeline(
    scan_paths={"t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz"},
    patient_id="P001",
    patient_age=55,
)
print(report)   # path of the generated Markdown report in reports/
```

On a CPU one patient takes a few minutes, mostly for MC Dropout; lower
`segmentation.mc_dropout_passes` in `config/Config.yaml` to make it faster.

---

## Retraining (optional)

Only needed to rebuild the models in `models/checkpoints/`. Download the datasets into `data/raw/`
(not committed) and run the training scripts in `src/stage3_grade_prediction/` and `src/stage4_risk_prediction/`.

| Dataset | Used for | Source |
|---|---|---|
| BraTS 2024 GLI | Segmentation evaluation, radiomics | [Synapse](https://www.synapse.org/) |
| TCGA-GBM / TCGA-LGG | Grade labels | [TCIA](https://www.cancerimagingarchive.net/) |
| BraTS survival, UPenn-GBM | Survival model | [Synapse](https://www.synapse.org/), [TCIA](https://www.cancerimagingarchive.net/) |

## Repository layout

```
app/            Streamlit app
config/         Config.yaml, PyRadiomics_Params.yaml
docs/           project report draft, results notes, figures/
models/         pretrained/ (MONAI SegResNet bundle), checkpoints/ (Grade_XGB.pkl, Risk_RSF.pkl)
reports/        evaluation CSVs, sample reports
segmented_masks/  example output masks
src/            pipeline stages 1–7 and pipeline.py
tests/          pytest suite
```

## Team

Roobak Kumar M · Mohish R · Sibin B · Tharun Vijai S A — supervised by Mr Nikhil S.
