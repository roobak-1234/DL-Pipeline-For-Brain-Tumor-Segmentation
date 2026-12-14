"""
Stage 2 — Grade Prediction Training & Ablation Suite
=====================================================
Trains and evaluates XGBoost and Logistic Regression classifiers for tumor grade prediction (LGG vs GBM).

Evaluation rules (to avoid optimistic results):
- Only scans with REAL radiomic features are used for radiomics models (no median-filled rows).
- Labels come from pathology metadata; 'BraTS_Extracted' rows (labelled from the mask's ET volume) are excluded,
  because that label is derived from the same mask the features come from.
- Folds are grouped by patient (StratifiedGroupKFold): all timepoints of one patient stay in the same fold.
- Feature selection, SMOTE and threshold tuning use the training fold only (threshold via inner grouped CV).
- The checkpoint saved is the exact configuration that was cross-validated (radiomics only, which the
  full extractor (config/PyRadiomics_Params.yaml) reproduces at inference time).
"""
from __future__ import annotations

import logging
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

NON_FEATURE_COLS = {"patient_id", "grade", "dataset_source", "sex", "vital_status", "event", "survival_days",
                    "days_to_death", "days_to_last_followup", "primary_diagnosis", "tumor_grade", "et_voxels", "subject_id"}


def _load_config(config_path: str = "config/Config.yaml") -> dict:
    if not os.path.exists(config_path):
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _subject_id(patient_id: str) -> str:
    # BraTS-GLI-02062-101 -> BraTS-GLI-02062 (the last block is the scan timepoint)
    return patient_id.rsplit("-", 1)[0] if patient_id.startswith("BraTS-") else patient_id


def prepare_grade_training_data(dataset_mode: str = "radiomics") -> tuple[pd.DataFrame, list[str]]:
    """
    dataset_mode:
      'radiomics' — only scans with real radiomic features (age + radiomics)
      'age_only'  — every labelled patient, age as the only feature (reference baseline)
    """
    processed_dir = Path("data/processed")
    df = pd.read_csv(processed_dir / "combined_grade_dataset.csv")
    df = df[df["dataset_source"] != "BraTS_Extracted"].dropna(subset=["grade"]).copy()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["age"] = df["age"].fillna(df["age"].median())

    if dataset_mode == "radiomics":
        df_rad = pd.read_csv(processed_dir / "Radiomic_Features.csv")
        rad_cols = [c for c in df_rad.columns if c not in NON_FEATURE_COLS]
        df = df.merge(df_rad[["patient_id"] + rad_cols], on="patient_id", how="inner")
        df[rad_cols] = df[rad_cols].apply(pd.to_numeric, errors="coerce")
        rad_cols = [c for c in rad_cols if df[c].notna().all() and df[c].nunique() > 1]
        feature_cols = ["age"] + rad_cols
    else:
        feature_cols = ["age"]

    df = df.copy()
    df["subject_id"] = df["patient_id"].map(_subject_id)
    logger.info(
        "Grade dataset (%s): %d scans | %d patients | GBM=%d | LGG=%d | features=%d",
        dataset_mode, len(df), df["subject_id"].nunique(),
        (df["grade"] == "GBM").sum(), (df["grade"] == "LGG").sum(), len(feature_cols),
    )
    return df.reset_index(drop=True), feature_cols


def _fit_predict(X_tr, y_tr, X_val, model_type, use_scale_pos_weight, use_smote, random_state):
    if use_smote and HAS_SMOTE:
        X_tr, y_tr = SMOTE(random_state=random_state, k_neighbors=min(5, int(np.bincount(y_tr).min()) - 1)).fit_resample(X_tr, y_tr)
    if model_type == "logistic_regression":
        scaler = StandardScaler().fit(X_tr)
        model = LogisticRegression(class_weight="balanced" if use_scale_pos_weight else None,
                                   max_iter=2000, random_state=random_state)
        model.fit(scaler.transform(X_tr), y_tr)
        return model.predict_proba(scaler.transform(X_val))[:, 1]
    model = _make_xgb(y_tr, use_scale_pos_weight, random_state)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_val)[:, 1]


def _make_xgb(y, use_scale_pos_weight, random_state=42, n_estimators=200):
    return XGBClassifier(
        n_estimators=n_estimators, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
        scale_pos_weight=float((y == 0).sum() / max(1, (y == 1).sum())) if use_scale_pos_weight else 1.0,
        eval_metric="logloss", random_state=random_state, n_jobs=2,
    )


def _lgg_f1_threshold(y_true, p_gbm) -> float:
    """Cut-off on P(GBM) that maximises LGG F1."""
    precisions, recalls, thresholds = precision_recall_curve((y_true == 0).astype(int), 1.0 - p_gbm)
    f1s = 2 * precisions * recalls / np.maximum(1e-6, precisions + recalls)
    best = int(np.argmax(f1s[:-1])) if len(thresholds) else 0
    return float(1.0 - thresholds[best]) if len(thresholds) else 0.5


def run_grade_experiment(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_type: str = "xgboost",
    use_scale_pos_weight: bool = False,
    use_smote: bool = False,
    use_feature_selection: bool = False,
    top_n_features: int = 35,
    tune_threshold: bool = False,
    n_folds: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Patient-grouped stratified K-fold CV for one configuration."""
    X = df[feature_cols].values.astype(np.float32)
    y = (df["grade"].values == "GBM").astype(np.int32)   # 0 = LGG, 1 = GBM
    groups = df["subject_id"].values
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    fold_aucs, fold_accs, all_true, all_pred = [], [], [], []
    selected_features_log = []

    for fold, (tr, va) in enumerate(cv.split(X, y, groups), start=1):
        assert not set(groups[tr]) & set(groups[va]), "patient leaked across folds"
        X_tr, X_val, y_tr, y_val = X[tr], X[va], y[tr], y[va]

        if use_feature_selection and X.shape[1] > top_n_features:
            lasso = LassoCV(cv=3, random_state=random_state, max_iter=5000).fit(StandardScaler().fit_transform(X_tr), y_tr)
            top = np.argsort(np.abs(lasso.coef_))[::-1][:top_n_features]
            if 0 not in top:  # always keep age
                top = np.append(top[:-1], 0)
            X_tr, X_val = X_tr[:, top], X_val[:, top]
            selected_features_log.append(f"Fold {fold} Top Features: {[feature_cols[i] for i in top[:10]]}...")

        p_val = _fit_predict(X_tr, y_tr, X_val, model_type, use_scale_pos_weight, use_smote, random_state)

        cutoff = 0.5
        if tune_threshold:
            # Pick the threshold from inner out-of-fold predictions on the TRAINING fold only.
            inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=random_state)
            p_inner = np.zeros(len(tr))
            for itr, iva in inner.split(X_tr, y_tr, groups[tr]):
                p_inner[iva] = _fit_predict(X_tr[itr], y_tr[itr], X_tr[iva], model_type,
                                            use_scale_pos_weight, use_smote, random_state)
            cutoff = _lgg_f1_threshold(y_tr, p_inner)

        y_pred = (p_val >= cutoff).astype(int)
        fold_aucs.append(roc_auc_score(y_val, p_val) if len(np.unique(y_val)) > 1 else np.nan)
        fold_accs.append(accuracy_score(y_val, y_pred))
        all_true.extend(y_val)
        all_pred.extend(y_pred)

    report = classification_report(all_true, all_pred, labels=[0, 1], target_names=["LGG", "GBM"],
                                   output_dict=True, zero_division=0)
    return {
        "mean_auc": float(np.nanmean(fold_aucs)),
        "std_auc": float(np.nanstd(fold_aucs)),
        "mean_acc": float(np.mean(fold_accs)),
        "gbm_f1": float(report["GBM"]["f1-score"]),
        "lgg_f1": float(report["LGG"]["f1-score"]),
        "selected_features_log": selected_features_log,
    }


def train_and_evaluate_all_stage2_configs(config_path: str = "config/Config.yaml") -> pd.DataFrame:
    cfg = _load_config(config_path)
    df_age, age_cols = prepare_grade_training_data("age_only")
    df, feature_cols = prepare_grade_training_data("radiomics")
    fast_cols = ["age"] + [c for c in feature_cols if c.startswith(("original_shape_", "original_firstorder_"))]
    deploy_cols = feature_cols[1:]  # full radiomics, no age (best in CV; also avoids an age shortcut)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "stage2_selected_features.log"

    configs = [
        {"name": "0. Age only (all labelled patients)", "data": (df_age, age_cols), "model_type": "xgboost"},
        {"name": "1. Baseline XGBoost (age + radiomics)", "model_type": "xgboost"},
        {"name": "2. + scale_pos_weight", "model_type": "xgboost", "scale": True},
        {"name": "3. + SMOTE (in-fold)", "model_type": "xgboost", "smote": True},
        {"name": "4. + LASSO feature selection (top 35, in-fold)", "model_type": "xgboost", "feat_sel": True},
        {"name": "5. + threshold tuning (inner CV)", "model_type": "xgboost", "scale": True, "smote": True,
         "feat_sel": True, "thresh": True},
        {"name": "6. Logistic Regression (balanced, top 35)", "model_type": "logistic_regression", "scale": True,
         "feat_sel": True},
        {"name": "7. Age + original shape/first-order only (fast extractor)", "data": (df, fast_cols),
         "model_type": "xgboost", "scale": True},
        {"name": "8. Deployed model: radiomics only, no age", "data": (df, deploy_cols), "model_type": "xgboost",
         "scale": True},
    ]

    results = []
    with open(log_path, "w") as f_log:
        f_log.write("=== Stage 2 Feature Selection Log ===\n\n")
        for c in configs:
            d, cols = c.get("data", (df, feature_cols))
            res = run_grade_experiment(
                df=d, feature_cols=cols, model_type=c["model_type"],
                use_scale_pos_weight=c.get("scale", False), use_smote=c.get("smote", False),
                use_feature_selection=c.get("feat_sel", False), tune_threshold=c.get("thresh", False),
            )
            results.append({
                "Configuration": c["name"],
                "Scans / Patients": f"{len(d)} / {d['subject_id'].nunique()}",
                "Mean ROC-AUC": f"{res['mean_auc']:.4f} ± {res['std_auc']:.4f}",
                "Mean Accuracy": f"{res['mean_acc']:.4f}",
                "GBM F1-Score": f"{res['gbm_f1']:.4f}",
                "LGG F1-Score": f"{res['lgg_f1']:.4f}",
                "_auc": res["mean_auc"],
            })
            for entry in res["selected_features_log"]:
                f_log.write(f"{c['name']} | {entry}\n")

    summary_df = pd.DataFrame(results)
    summary_df.drop(columns="_auc").to_csv(reports_dir / "stage2_grade_ablation.csv", index=False)
    print("\n" + "=" * 80)
    print("      STAGE 2 (GRADE PREDICTION) ABLATION — PATIENT-GROUPED 5-FOLD CV")
    print("=" * 80)
    print(summary_df.drop(columns="_auc").to_string(index=False))
    print("=" * 80 + "\n")

    # Save exactly configuration 8 (needs the full PyRadiomics extractor at inference: LoG + wavelet).
    X = df[deploy_cols].values.astype(np.float32)
    le = LabelEncoder().fit(df["grade"].values)        # classes_ = ['GBM', 'LGG']; predict_grade decodes via le
    model = _make_xgb(le.transform(df["grade"].values), True)
    model.fit(X, le.transform(df["grade"].values))
    checkpoint_data = {
        "model": model,
        "label_encoder": le,
        "feature_cols": deploy_cols,
        "version": "v3.0-grouped-cv",
        "dataset_name": "BraTS-GLI scans with real radiomics",
        "dataset_size": len(df),
        "n_patients": int(df["subject_id"].nunique()),
        "cv_auc_mean": float(results[-1]["_auc"]),
        "trained_at": datetime.now().isoformat(),
    }
    with open(Path(cfg["paths"]["models"]["grade_model"]), "wb") as f:
        pickle.dump(checkpoint_data, f)
    logger.info("Saved grade checkpoint (CV AUC %.4f)", checkpoint_data["cv_auc_mean"])
    return summary_df.drop(columns="_auc")


if __name__ == "__main__":
    train_and_evaluate_all_stage2_configs()
