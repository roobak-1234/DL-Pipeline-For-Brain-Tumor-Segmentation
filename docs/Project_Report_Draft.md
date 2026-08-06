# docs/report_draft.md — NeuroPriority Project Report Draft

## Abstract
NeuroPriority is a 7-stage deep learning and classical ML pipeline for brain
tumor MRI analysis. The system goes beyond segmentation to provide grade
prediction, survival risk assessment, a rule-based surgery priority score,
model explainability via Grad-CAM and SHAP, and a template-based clinical report.

## 1. Introduction
Brain tumor grading and surgical prioritisation are critical clinical tasks...
*(expand in final report)*

## 2. Methodology

### Stage 1 — Segmentation
MONAI BraTS pretrained bundle with MC Dropout for uncertainty estimation.

### Stage 2 — Radiomic Feature Extraction
PyRadiomics extracts shape, first-order, GLCM, GLRLM, GLSZM, GLDM features.

### Stage 3 — Grade Prediction
XGBoost classifier (LGG vs GBM) evaluated with stratified 5-fold cross-validation.

### Stage 4 — Risk Prediction
Random Survival Forest trained on BraTS survival dataset.
Evaluated with concordance index (C-index).

### Stage 5 — Priority Scoring
Rule-based 0–100 score using grade, risk, location (Harvard-Oxford atlas), and uncertainty.

### Stage 6 — Explainability
Grad-CAM for segmentation CNN. SHAP TreeExplainer for XGBoost grade model.

### Stage 7 — Report
Jinja2 Markdown template. TF-IDF QA system. No external API calls.

## 3. Experiments & Results
*(to be filled after training)*

## 4. Discussion

## 5. Conclusion

## References
- Isensee et al. (2021) nnU-Net. Nature Methods.
- Cardoso et al. (2022) MONAI. arXiv.
- van Griethuysen et al. (2017) PyRadiomics. Cancer Research.
- Kervadec et al. (2019) Boundary loss. MIDL.
- Kirkpatrick et al. (2017) EWC. PNAS.
- Lundberg & Lee (2017) SHAP. NeurIPS.
- Selvaraju et al. (2017) Grad-CAM. ICCV.
