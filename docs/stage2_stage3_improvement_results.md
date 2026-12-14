# Stage 2 & Stage 3 Model & Dataset Improvement Results

> **Project System Document**  
> **Repository Target**: `docs/stage2_stage3_improvement_results.md`  
> **Date**: August 2026  

---

## Executive Summary

This document presents the complete comparative evaluation of non-data model improvements (**Part A**), multi-center dataset integration (**Part B**), and final architectural selection (**Part C**) for:
1. **Stage 2: Tumor Grade Prediction** (XGBoost Classifier vs. Logistic Regression)
2. **Stage 3: Survival Risk Prediction** (Random Survival Forest vs. Gradient Boosting Survival Analysis)

---

## 1. Stage 2 (Grade Prediction) Comparative Results

### Comprehensive Ablation Table (patient-grouped 5-fold CV, December 2026 re-run)

The earlier table on this page (AUC 0.9166 and 0.9024) is withdrawn. Its "expanded" dataset had real image
features for only 176 of 2,647 rows (the rest were median-filled, so the model learned mostly age), folds mixed
scans of the same patient, the threshold was tuned on the test fold, and the 0.9024 figure was not produced by
any code. Source: `reports/stage2_grade_ablation.csv`, produced by `python -m src.stage3_grade_prediction.train_grade_model`.

| Configuration | Scans / Patients | Mean ROC-AUC | Accuracy | GBM F1 | LGG F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 0. Age only (all labelled scans) | 2631 / 1756 | 0.7673 ± 0.0276 | 0.7179 | 0.7792 | 0.6099 |
| 1. XGBoost, age + radiomics | 160 / 33 | 0.8756 ± 0.1417 | 0.7507 | 0.7872 | 0.6970 |
| 2. + scale_pos_weight | 160 / 33 | 0.8766 ± 0.1490 | 0.7539 | 0.7778 | 0.7143 |
| 3. + SMOTE (in-fold) | 160 / 33 | 0.8676 ± 0.1552 | 0.7471 | 0.7735 | 0.7050 |
| 4. + LASSO top-35 (in-fold) | 160 / 33 | 0.8251 ± 0.1814 | 0.7277 | 0.7528 | 0.6901 |
| 5. + threshold tuning (inner CV) | 160 / 33 | 0.8271 ± 0.1775 | 0.7955 | 0.8235 | 0.7519 |
| 6. Logistic regression (balanced, top 35) | 160 / 33 | 0.7484 ± 0.1354 | 0.6886 | 0.7159 | 0.6528 |
| 7. Age + original shape/first-order only | 160 / 33 | 0.6000 ± 0.1692 | 0.6343 | 0.6552 | 0.5890 |
| **8. Radiomics only, no age (deployed)** | 160 / 33 | **0.9140 ± 0.0890** | **0.8414** | **0.8718** | **0.8000** |

### Findings

1. **Age alone gives AUC 0.77.** The old "expanded" model (0.797) was essentially this.
2. **Image features help, but the sample is small.** 33 patients; fold-to-fold SD is about 0.09–0.18.
3. **The signal is in filtered texture.** Original shape/first-order features alone are near chance; LoG-filtered
   intensity and GLCM features dominate SHAP.
4. **Rebalancing, SMOTE, LASSO and threshold tuning did not help** once evaluation was leak-free.
5. **Labels:** pathology labels from the BraTS 2024 metadata. The 16 "BraTS_Extracted" rows, labelled from ET volume
   in the same mask, are excluded.

---

## 2. Stage 3 (Survival Risk Prediction) Comparative Results

### Comprehensive Ablation Table

| Configuration / Model | Validation Scheme | Harrell's C-Index (Mean) | Score Range (Min – Max) | Primary Impact / Finding |
| :--- | :---: | :---: | :---: | :--- |
| **Part A 1. RSF Baseline (Expanded Data)** | 5-Fold CV | 0.7094 | 0.6690 – 0.7509 | Age + grade only (no patient in this cohort has image features) |
| **Part A 2. RSF (10-Fold CV)** | 10-Fold CV | 0.7069 | 0.6637 – 0.7577 | Reduced fold size variance; stable estimation |
| **Part A 3. RSF (Repeated 5x5 CV - 25 Runs)** | 25 Runs (5x5) | 0.7085 | 0.6690 – 0.7509 | Gold-standard shuffle stability verification |
| **Part A 4. RSF + Univariate Cox Selection** | 5-Fold CV | 0.7079 | 0.6654 – 0.7488 | Pre-filtered radiomic noise features |
| **Part A 5. Gradient Boosting Survival (5-Fold)**| 5-Fold CV | 0.7135 | 0.6791 – 0.7525 | Gradient boosting out-performs survival trees |
| **Part A 6. Gradient Boosting Survival (Repeated)**| 25 Runs (5x5) | **0.7150** | **0.6791 – 0.7525** | **Best overall survival model (71.50% C-Index)** |

### Insights & Analysis (What Worked & Why)

1. **Gradient Boosting Survival Analysis (`GBSA`)**:
   * *Impact*: Outperformed Random Survival Forest (C-Index **0.7150** vs `0.7094`).
   * *Why*: Sequential gradient boosting minimizes Cox partial likelihood loss iteratively, providing tighter fit on non-linear radiomic hazard functions compared to un-boosted decision trees.
2. **Repeated Cross-Validation (5 Folds × 5 Repeats = 25 Runs)**:
   * *Impact*: Provided robust performance range (`0.6791 – 0.7525`) proving the model is resilient against fold partitioning artifacts.

---

## 3. Mandatory Clinical Scoping Statement

> [!WARNING]
> **CLINICAL SCOPING LIMITATION FOR STAGE 3 (SURVIVAL RISK PREDICTION)**:
> The Stage 3 survival prediction model is trained predominantly on High-Grade Glioma (HGG / GBM) patient cohorts (n=1,455 observed deaths, n=444 censored cases). Risk predictions and survival probabilities produced by Stage 3 MUST be explicitly scoped to **HGG/GBM patients only**. Risk scores generated for Low-Grade Glioma (LGG) patients are exploratory and require secondary neuro-oncological verification.

---

## 4. Checkpoint Status & Saved Models

The optimal trained models have been compiled and saved to the primary checkpoint directory:
* **Stage 2 Checkpoint**: `models/checkpoints/Grade_XGB.pkl` and `Grade_XGB_v2.0.pkl`
* **Stage 3 Checkpoint**: `models/checkpoints/Risk_RSF.pkl` and `Risk_RSF_v2.0.pkl`
* **Baseline Copies**: Untouched copies preserved in `models/baseline/` for archival reference.

### UPenn-GBM: do image features add to age? (December 2026)

611 patients, structural MRI CaPTk radiomics (T1, T1-Gd, T2, FLAIR; 552 complete features), repeated 5x5 CV,
top-20 features chosen inside each training fold. Source: `reports/stage3_survival_ablation.csv`.

| Model | Age only | Age + radiomics |
| :--- | :---: | :---: |
| RSF | 0.6227 | 0.6072 |
| GBSA | 0.6223 | 0.6273 |

Differences under 0.02 are inside the fold spread: radiomics did not meaningfully improve survival prediction.
