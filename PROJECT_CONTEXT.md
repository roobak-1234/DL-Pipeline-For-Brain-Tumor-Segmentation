# NeuroScan — Complete Project Context
*Save this file and share it at the start of a new session to resume exactly where we left off.*

---

## What This Project Is

**NeuroScan** is a VII Semester Final Year project.
It is an AI-powered clinical decision support system for brain tumor MRI analysis.
A doctor uploads a brain MRI scan → the system runs it through a 5-stage pipeline → outputs a full clinical report with a surgery priority score.

**Key differentiator from plain segmentation projects:**
It doesn't just find the tumor — it grades it, predicts survival risk, assigns a surgery priority score, and explains the AI's reasoning. All in one automated pipeline.

---

## The 5-Stage Pipeline (Final Numbering)

> **Note:** Feature extraction (radiomic) is internal to Stage 1 output → Stage 2 input.
> It is NOT presented as a separate stage in the UI/report — it runs behind the scenes.
> Stages 4 and 5 (Explainability + Report) are combined because both serve the same
> output purpose: helping the doctor understand and act on the result.

```
STAGE 1 — Segmentation and Feature Extraction
  Input : 4 MRI modalities (T1, T1ce, T2, FLAIR) — NIfTI
  Model : MONAI BraTS pretrained bundle (SegResNet / nnU-Net)
  Output: Tumor mask (H×W×D) + uncertainty map + radiomic features
  Extra : MC Dropout → 20 passes → per-voxel entropy
          PyRadiomics extracts ~1000 shape & texture features
          from mask → radiomic_features.csv
          ↓
STAGE 2 — Grade Prediction
  Input : radiomic_features.csv + clinical_labels.csv
  Model : XGBoost classifier
  Task  : Binary classification — LGG (low grade) vs GBM
  Eval  : Stratified 5-fold cross-validation → AUC mean±std
  Output: grade ('LGG'/'GBM') + P(GBM) probability
          ↓
STAGE 3 — Survival Risk Prediction
  Input : radiomic_features.csv + clinical_labels.csv
  Model : Random Survival Forest (scikit-survival)
  Task  : Predict overall survival (time-to-event)
  Eval  : K-fold concordance index (C-index)
  Output: risk_score (float) + P(survival > 1 year)
          ↓
STAGE 4 — Surgery Priority Scoring
  Input : grade, risk_score, tumor location, uncertainty
  Method: Pure Python rule engine (NO ML)
  Score : 0-100 weighted sum:
          Grade (30) + Risk (30) + Location (25) + Uncertainty (15)
  Floor : GBM cannot ever be "Routine" (clinical rule)
  Tier  : Urgent (>=80) / Moderate (>=50) / Routine (<50)
  Atlas : nilearn Harvard-Oxford for location lookup
          ↓
STAGE 5 — Explainability + Report
  Explainability:
    - Grad-CAM: heatmap on segmentation CNN (2D axial slice)
    - SHAP TreeExplainer: top features for grade model
    - SHAP KernelExplainer: top features for risk model
  Report:
    - Jinja2 Markdown template → timestamped .md file
    - QA system: TF-IDF cosine similarity over 10 Q&A pairs
    - ZERO external API calls anywhere
  UI: Streamlit app (file upload → pipeline → report)
```

---

## Project Location

```
Root: E:\College_assets\Mini and Final Projects\VII SEM\Brain_Tumor_Segmentation\neuropriority\
Venv: .venv\  (Python 3.10.11)
```

Activate venv every session:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

---

## What Is DONE and VERIFIED WORKING

| Item | Status | How verified |
|------|--------|-------------|
| Project folder structure | DONE | All 60+ files exist |
| .venv Python 3.10.11 | DONE | python --version |
| config/Config.yaml | DONE | Central config, capitalized |
| BraTS2024 Small Dataset | DONE | 200 patients extracted in `data/raw/brats2024/` |
| Clinical_Labels.csv generated | DONE | 1,037 patients (566 GBM + 471 LGG) |
| Radiomic_Features.csv extracted | DONE | 176 BraTS scans × 1,069 features via PyRadiomics (160 with pathology labels, 33 patients) |
| Stage 1 Segmentation Inference | VERIFIED | `brats2024_scan_paths()` & MONAI transforms verified |
| Stage 1 Real Dice (38 local post-treatment patients) | MEASURED | WT 0.781, TC 0.445, ET 0.577 (mean 0.601); uncertainty vs WT Dice Spearman -0.24, p=0.14; tau 0.15 flags 35/38, needs recalibration (`reports/stage1_real_dice_uncertainty.csv`) |
| Stage 1 Unit Tests | 3/3 PASSED | `pytest tests/test_stage1.py -v` |
| Stage 2 Grade Prediction Model | TRAINED & SAVED | **CV AUC: 0.914 ± 0.089**, patient-grouped (`Grade_XGB.pkl`, v3.0) |
| Stage 2 Live Inference Test | WITHDRAWN | The earlier 5/5 test used training patients |
| Stage 3 Risk Model | TRAINED & SAVED | **C-Index: 0.7094–0.7150**, age + grade (`Risk_RSF.pkl`) |
| Stage 4 Priority Rules | 13/13 PASSED | `pytest tests/test_stage5_priority_rules.py -v` (uncertainty = review flag, weights 35/35/30) |
| Stage 4 Priority Score in Report | DONE | Score, Tier, Location, Reasons rendered in `report_template.md.j2` |
| Stage 4 Brain Atlas Lookup | DONE | Dynamic `mask_to_mni_centroid()` + `lookup_atlas_region()` in pipeline |
| Stage 5 SHAP Grade Explainability | DONE | `explain_grade_prediction()` wired in pipeline (runs when `skip_explainability=False`) |
| Stage 5 Grad-CAM | GRACEFUL | Returns None safely if layer path missing; non-fatal |
| End-to-End Pipeline Test | 21/21 PASSED | `pytest tests/ -v` (2:11 min)

---

## Package Install Status

| Package | Status |
|---------|--------|
| numpy 2.2.6 | INSTALLED |
| scipy 1.15.3 | INSTALLED |
| pandas 2.3.3 | INSTALLED |
| pyyaml 6.0.3 | INSTALLED |
| pyradiomics 3.0.1 | INSTALLED (--no-build-isolation + MSVC required) |
| SimpleITK 2.5.6 | INSTALLED |
| nibabel | INSTALLED |
| pytest 9.1.1 | INSTALLED |
| torch 2.13.0 | INSTALLED (CPU) |
| torchvision 0.28.0 | INSTALLED |
| monai 1.6.0 | INSTALLED |
| nnunetv2 2.8.1 | INSTALLED |
| xgboost, scikit-learn, scikit-survival | verify with pip show |
| shap, grad-cam, nilearn, jinja2, streamlit | verify with pip show |

IMPORTANT: pyradiomics must always be installed separately:
  pip install pyradiomics==3.0.1 --no-build-isolation
  (DO NOT include in pip install -r requirements.txt run — it fails due to build isolation)

---

## Dataset Status

### What We Have
| File | Location | Content |
|------|----------|---------|
| TCGA-GBM.gz | data/raw/tcga_gbm/ | 6,586 clinical rows — GBM patients |
| TCGA-LGG.gz | data/raw/tcga_lgg/ | 8,004 clinical rows — LGG patients |
| clinical_labels.csv | data/processed/ | 1,037 unique patients, clean |

### clinical_labels.csv Columns
- patient_id (e.g. TCGA-06-0125)
- grade (GBM or LGG)
- vital_status (Alive or Dead)
- event (1=Dead, 0=Alive — for survival model)
- survival_days (days_to_death if dead, else days_to_last_followup)
- days_to_death, days_to_last_followup
- age_at_index
- tumor_grade, primary_diagnosis

### What We DON'T Have Yet
| Data | Where to get | Needed for |
|------|-------------|-----------|
| BraTS 2024 MRI scans (.nii.gz) | synapse.org — register & request | Stage 1, radiomic extraction |
| radiomic_features.csv | Auto-generated by Stage 1+2 on BraTS scans | Stage 2 and 3 training |

IMPORTANT: The grade model (Stage 2) and risk model (Stage 3) need BOTH:
- clinical_labels.csv — HAVE THIS
- radiomic_features.csv — need BraTS MRI scans to generate

---

## File Map (All Source Files)

```
src/
  stage1_segmentation/
    load_pretrained.py      — loads MONAI BraTS bundle / nnU-Net checkpoint
    inference.py            — BraTS preprocessing + model forward pass → mask
    uncertainty.py          — MC Dropout x20 passes → entropy map

  stage2_feature_extraction/
    extract_radiomics.py    — PyRadiomics wrapper → radiomic_features.csv
    parse_tcga_clinical.py  — TCGA GDC parser → clinical_labels.csv [DONE]

  stage3_grade_prediction/
    train_grade_model.py    — XGBoost + 5-fold CV → grade_xgb.pkl
    predict_grade.py        — load checkpoint → ('GBM', 0.87)

  stage4_risk_prediction/
    train_risk_model.py     — Random Survival Forest + C-index → risk_rsf.pkl
    predict_risk.py         — risk score + 1-year survival probability

  stage5_priority_score/
    priority_rules.py       — rule engine 0-100 score [11/11 TESTS PASS]
    brain_atlas.py          — nilearn atlas → region name

  stage6_explainability/
    gradcam.py              — Grad-CAM on 2D axial slice
    shap_explain.py         — SHAP for XGBoost + RSF models

  stage7_report/
    generate_report.py      — Jinja2 → .md report (no API)
    qa_matcher.py           — TF-IDF QA (no API)
    templates/
      report_template.md.j2 — clinical report template

  pipeline.py               — end-to-end orchestrator

app/
  streamlit_app.py          — Streamlit UI

tests/
  test_stage5_priority_rules.py  — 11/11 passing
  test_stage1.py                 — entropy shape, MC dropout uncertainty
  test_pipeline_end_to_end.py    — mocked integration test
```

---

## Immediate Next Steps (In Order)

Step 1 — Verify all tests still pass:
  pytest tests/ -v
  Expected: 21/21 PASSED

Step 2 — Run the Streamlit app:
  streamlit run app/streamlit_app.py
  Upload 4 MRI .nii.gz files → Run Pipeline → Download report
  The report now shows: Stage 4 Priority Score + Tier + Location + Clinical Reasons

Step 3 — Test SHAP in report (optional, slower ~5s extra):
  Edit app/streamlit_app.py line: skip_explainability=False
  Report will include top-10 SHAP radiomic features for grade prediction

Step 4 — Write the final project report:
  docs/Project_Report_Draft.md — expand placeholder sections
  Use evaluate_all_metrics.py output for Experiments & Results section

Step 5 — (Optional) Enable MC Dropout uncertainty:
  In pipeline.py, replace uncertainty=0.0 with:
    from src.stage1_segmentation.uncertainty import mc_dropout_uncertainty
    _, entropy_map = mc_dropout_uncertainty(model, image_tensor, config_path)
    uncertainty = float(np.mean(entropy_map))
  This adds ~20 extra forward passes (slow on CPU)

---

## Key Design Rules (NEVER BREAK)

1. No external API calls anywhere in Stage 5/7 — TF-IDF + Jinja2 only
2. No hardcoded paths — everything reads from config/config.yaml
3. No global pip installs — always activate .venv first
4. Honest evaluation — k-fold CV, report mean+/-std, never cherry-pick a single run
5. GBM clinical floor — GBM score can never be < 50 (Routine is clinically wrong)
6. Never commit data/raw/, data/processed/, models/, .venv/ to git

---

## Known Issues / Gotchas

| Issue | Solution |
|-------|---------|
| pyradiomics fails with No module named numpy in pip install -r | Install separately: pip install pyradiomics==3.0.1 --no-build-isolation |
| pyradiomics==3.1.0 rejected by pip | PyPI metadata bug — use ==3.0.1 |
| Tests run with global Python not venv | Always use .venv\Scripts\python.exe -m pytest |
| survival_days has 1 negative value (min=-1) | Filter out rows where survival_days < 0 before training |

---

## Stage Renaming (5-Stage Presentation vs 7-Stage Code)

The code folders keep original names (stage1_ through stage7_).
The 5-stage numbering is for the report/slides/README ONLY:

| Presentation | Code folders |
|-------------|-------------|
| Stage 1: Segmentation and Feature Extraction | stage1_segmentation/ + stage2_feature_extraction/ |
| Stage 2: Grade Prediction | stage3_grade_prediction/ |
| Stage 3: Risk Prediction | stage4_risk_prediction/ |
| Stage 4: Surgical Priority Score | stage5_priority_score/ |
| Stage 5: Explainability and Report | stage6_explainability/ + stage7_report/ |

---

Last updated: 2026-09-03
Python: 3.10.11
Hardware: CPU-only (no GPU locally — use Colab for training heavy stages)
Patients in clinical_labels.csv: 1,037 (566 GBM + 471 LGG)
Tests passing: 21/21 (all tests)
