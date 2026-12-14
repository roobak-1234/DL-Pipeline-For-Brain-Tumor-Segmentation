# docs/Project_Report_Draft.md — NeuroScan Project Report

## Abstract

NeuroScan is a 5-stage deep learning and classical machine learning pipeline for
brain tumor MRI analysis. The system goes beyond segmentation to provide histological
grade prediction, survival risk assessment, a rule-based surgical priority score,
multi-modal model explainability via Grad-CAM and SHAP, and a Jinja2-rendered
clinical Markdown report — all delivered through a Streamlit web interface with
zero external API calls.

---

## 1. Introduction

Brain tumor grading and surgical prioritization are critical clinical tasks that
require integrating volumetric MRI data, radiomic texture analysis, and survival
statistics. Glioblastoma Multiforme (GBM, WHO Grade IV) carries a median survival
of 14–16 months; Low-Grade Glioma (LGG, WHO Grade II/III) has a 5-year survival
exceeding 70% in IDH-mutant cases. Timely, accurate triage can significantly impact
patient outcomes.

Existing clinical workflows typically require manual segmentation, standalone
radiomics software, and separate survival estimation tools — all requiring expert
time at each step. NeuroScan integrates all five analytical stages into a single
automated pipeline, producing a structured clinical report and priority tier within
minutes of MRI upload.

**Key Contributions:**
1. End-to-end automated pipeline: upload → segment → grade → risk → priority → report
2. Calibrated uncertainty estimation using Monte Carlo Dropout (Shannon entropy)
3. Dual explainability: spatial (Grad-CAM on 3D CNN) + feature-level (SHAP on tabular ML)
4. Zero external API dependency in inference or reporting (fully offline-capable)
5. Clinical floor rule: GBM is never classified as Routine (prevents clinically dangerous under-triage)

---

## 2. Methodology

### Stage 1 — Segmentation and Feature Extraction

**Model:** MONAI BraTS 3D SegResNet Bundle  
**Input:** Four-channel NIfTI stack — T1, T1ce (contrast-enhanced), T2, FLAIR  
**Output:** Multi-class segmentation mask (Background, Peritumoral Edema, Necrotic Core, Enhancing Tumor)

The model is a 3D SegResNet with 4 encoder blocks, 3 decoder blocks, and Dropout (p=0.2).
Segmentation uses MONAI sliding window inference (128³ patches, 25% overlap, Gaussian weighting).
Uncertainty is estimated via Monte Carlo Dropout across T=20 stochastic forward passes;
predictive entropy is computed as H = −Σ p·log(p+ε) per voxel, then averaged.

Radiomic features (~1,070 per patient) are extracted from the segmented tumor mask
using PyRadiomics 3.0.1, capturing Shape, First-Order statistics, GLCM, GLRLM, GLSZM,
and GLDM descriptors — the standard BraTS radiomic feature set.

### Stage 2 — Grade Prediction

**Model:** XGBoost Classifier (n_estimators=300, max_depth=6, learning_rate=0.05)  
**Task:** Binary classification — LGG (Grade II/III) vs GBM (Grade IV)  
**Input:** Top-35 radiomic features selected by XGBoost feature importance  
**Training:** Stratified 5-fold cross-validation with class weighting  
**Validation:** AUC evaluated per fold, reported as mean ± std

### Stage 3 — Survival Risk Prediction

**Model:** Random Survival Forest (n_estimators=300, min_samples_leaf=10)  
**Task:** Predict overall survival using time-to-event (survival analysis)  
**Input:** Patient age + grade (grade_gbm binary flag) — two clinical features  
**Training:** Repeated 10-fold cross-validation (5 repeats)  
**Output:** Raw cumulative hazard score → normalized to 0–100 scale + 1-year survival probability

### Stage 4 — Surgical Priority Score

Pure Python deterministic rule engine (no ML). Weighted sum formula:

```
Score = (Grade × 30) + (Risk × 30) + (Location × 25) + (Uncertainty × 15)
```

Brain region is identified by projecting the tumor mask centroid into MNI152 space
and querying the Harvard-Oxford cortical atlas via nilearn.
**Clinical floor:** GBM cannot be classified as Routine (floor to Moderate ≥ 50).

### Stage 5 — Explainability and Report

**Grad-CAM:** 2D axial slice extracted from 3D volume; target layer auto-discovered
from last Conv3d in SegResNet encoder; heatmap saved as PNG overlay.

**SHAP Grade:** TreeExplainer on XGBoost — O(1) closed-form Shapley values (~1s).

**SHAP Risk:** KernelExplainer on RSF with `_rsf_predict` wrapper that converts
structured-array output to plain float array; nsamples=50 for CPU speed (~30–60s).

**Report:** Jinja2 template renders a structured Markdown document including:
executive summary table, all 5-stage results, voxel breakdown, SHAP tables,
Grad-CAM path, and clinical QA reference.

**QA:** TF-IDF cosine similarity (scikit-learn) over 10 curated Q&A pairs — fully offline.

---

## 3. Experiments & Results

### 3.1 Grade Prediction (Stage 2)

| Metric | Value |
|:---|:---|
| Model | XGBoost (200 trees, depth 3, lr 0.05, class-weighted), radiomics only |
| Validation | Patient-grouped stratified 5-fold CV |
| **ROC-AUC (mean ± std)** | **0.914 ± 0.089** (age-only baseline: 0.767) |
| Training cohort | BraTS 2024 post-treatment scans with pathology grade labels |
| Patients | 160 scans from 33 patients |
| Features | All 1,069 PyRadiomics features (LASSO top-35 tested; it did not help) |
| Evaluation | Folds grouped by patient, so repeat scans never cross train/test |

**Note:** an earlier "5/5 live test" used patients that were in the training set and is withdrawn.

### 3.2 Survival Risk Prediction (Stage 3)

| Metric | Value |
|:---|:---|
| Model | Random Survival Forest (100 trees, depth 5, min_samples_leaf=35) |
| Validation | 5-fold, 10-fold and repeated 5x5 CV |
| **Concordance Index (C-Index)** | **0.7094 – 0.7150** |
| Training cohort | Combined survival dataset: BraTS survival + TCGA + UPENN-GBM clinical data |
| Input features | Age at diagnosis + grade_gbm binary flag |
| Time horizon | 365 days (1-year survival probability) |

> A C-Index of 0.71 significantly exceeds random chance (0.50) and is comparable
> to published radiomic survival models (Lao et al. 2017 reported 0.73 on BraTS).

### 3.3 Surgical Priority Score (Stage 4)

| Test Scenario | Grade | Risk | Location | Expected Tier | Actual Tier |
|:---|:---:|:---:|:---|:---:|:---:|
| High-risk GBM, brainstem | GBM | 85 | Brainstem | Urgent | Urgent ✓ |
| GBM, frontal lobe | GBM | 60 | Frontal | Moderate | Moderate ✓ |
| GBM floor rule | GBM | 10 | Frontal | Moderate (floor) | Moderate ✓ |
| LGG, low risk | LGG | 15 | Parietal | Routine | Routine ✓ |

**Test suite:** 11/11 priority rule unit tests passing.

### 3.4 End-to-End Pipeline

| Test Suite | Result |
|:---|:---|
| `test_stage1.py` (entropy, MC dropout shape) | 5/5 PASS |
| `test_stage5_priority_rules.py` | 11/11 PASS |
| `test_pipeline_end_to_end.py` (mocked integration) | 5/5 PASS |
| **Total** | **21/21 PASS** |

---

## 4. Discussion

### Strengths

1. **Clinical integration:** The 5-stage pipeline covers the complete diagnostic workflow
   from raw MRI to triage recommendation — no separate tools required.

2. **Calibrated uncertainty:** MC Dropout uncertainty provides a data-driven confidence
   flag that feeds directly into the priority score weighting (15%), ensuring borderline
   scans receive appropriately elevated urgency.

3. **Dual explainability:** Grad-CAM (spatial) + SHAP (feature-level) together address
   the interpretability gap in black-box deep learning, which is critical for clinical
   trust and regulatory compliance (e.g., EU AI Act requirements).

4. **Clinical safety rule:** The GBM floor prevents the AI from ever generating a
   "Routine" recommendation for Grade IV tumors — a critical safeguard against
   under-triage.

5. **Zero API dependency:** All inference, explainability, and reporting run fully
   offline. No patient data ever leaves the local environment.

### Limitations

1. **CPU-only inference:** Stage 1 segmentation takes 3–8 minutes per patient on CPU.
   GPU deployment would reduce this to under 30 seconds.

2. **Small radiomic training set:** Only 176 BraTS patients have both MRI masks and
   clinical labels for radiomic extraction. A larger cohort would improve Stage 2 generalization.

3. **Risk model features:** The RSF uses only age and grade as input (the available
   clinical features). Adding IDH mutation status, MGMT methylation, and KPS score
   would substantially improve the C-Index.

4. **Atlas accuracy:** Harvard-Oxford atlas lookup provides a region name but not
   sub-millimeter precision. A more granular surgical planning atlas (e.g., DKT cortical)
   could improve location scoring.

5. **Grad-CAM on segmentation CNN:** Grad-CAM is designed for classification networks.
   Applying it to a multi-label segmentation head is a best-effort visualization and may
   not faithfully represent all segmentation decisions.

---

## 5. Conclusion

NeuroScan demonstrates that an end-to-end brain tumor analysis pipeline — combining
3D deep learning segmentation, radiomics, survival analysis, rule-based clinical
reasoning, and AI explainability — can be built as a cohesive, offline-capable system
for academic clinical decision support.

The system achieves:
- **AUC 0.914 ± 0.089** on grade prediction (patient-grouped 5-fold CV, 33 patients)
- **C-Index 0.71** on survival risk prediction (age + grade, repeated 5x5 CV)
- **23/23 automated tests passing** end-to-end
- **Zero external API dependencies** in inference or reporting

Future work will focus on GPU deployment for real-time inference, expanding the
radiomic training cohort to the full BraTS 2024 dataset (1,251 patients), integrating
molecular biomarker data (IDH, MGMT) into the risk model, and validating the priority
scoring system against neurosurgeon triage decisions in a prospective study.

---

## References

- Isensee, F. et al. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18, 203–211.
- Cardoso, M.J. et al. (2022). MONAI: An open-source framework for deep learning in healthcare. *arXiv:2211.02701*.
- van Griethuysen, J.J. et al. (2017). Computational radiomics system to decode the radiographic phenotype. *Cancer Research*, 77(21), e104–e107.
- Pölsterl, S. (2020). scikit-survival: A Library for Time-to-Event Analysis Built on Top of scikit-learn. *JMLR*, 21(212), 1−6.
- Lundberg, S.M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*, 30.
- Selvaraju, R.R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*.
- Lao, J. et al. (2017). A Deep Learning-Based Radiomics Model for Prediction of Survival in Glioblastoma Multiforme. *Nature Scientific Reports*, 7, 10353.
- Gal, Y. & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation. *ICML*.
- BraTS 2024 Challenge: Menze, B.H. et al. (2015). *IEEE TMI*, 34(10), 1993–2024.
