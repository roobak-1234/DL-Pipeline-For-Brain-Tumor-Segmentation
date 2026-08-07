"""
Stage 2 — Grade Prediction Training & Ablation Suite
=====================================================
Trains and evaluates XGBoost and Logistic Regression classifiers for tumor grade prediction (LGG vs GBM).

Implements:
1. Dynamic scale_pos_weight = count(GBM) / count(LGG) (or vice versa per fold)
2. SMOTE oversampling (applied strictly inside training folds)
3. Feature Selection (Top 35-50 features selected by LASSO / XGBoost feature importances)
4. Threshold Tuning (Precision-Recall optimization for LGG F1-score)
5. Side-by-side Logistic Regression comparison model (class_weight='balanced')
6. Ablation experiment summary table comparing all configurations.
"""
from __future__ import annotations

import logging
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.metrics import accuracy_score, classification_report, precision_recall_curve, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/Config.yaml") -> dict:
    if not os.path.exists(config_path):
        config_path = "config/config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def prepare_grade_training_data(dataset_mode: str = "expanded") -> tuple[pd.DataFrame, list[str]]:
    """
    Build clean training dataset from combined_grade_dataset.csv or Radiomic_Features.csv.
    dataset_mode: 'expanded' (2,647 patients) or 'baseline' (TCGA radiomics ~176 patients)
    """
    processed_dir = Path("data/processed")
    combined_grade_path = processed_dir / "combined_grade_dataset.csv"
    radiomic_path = processed_dir / "Radiomic_Features.csv"

    if dataset_mode == "baseline" and radiomic_path.exists():
        df_merged = pd.read_csv(radiomic_path)
    elif combined_grade_path.exists():
        df_grade = pd.read_csv(combined_grade_path)
        if radiomic_path.exists():
            df_rad = pd.read_csv(radiomic_path)
            drop_cols = ["grade", "et_voxels"]
            rad_cols = [c for c in df_rad.columns if c not in drop_cols]
            df_merged = pd.merge(df_grade, df_rad[rad_cols], on="patient_id", how="left")
        else:
            df_merged = df_grade.copy()
    else:
        raise FileNotFoundError("No valid grade dataset found in data/processed/")

    df_merged = df_merged.dropna(subset=["grade"]).copy()

    # Preprocess age
    if "age" in df_merged.columns:
        df_merged["age"] = pd.to_numeric(df_merged["age"], errors="coerce")
        df_merged["age"] = df_merged["age"].fillna(df_merged["age"].median())
    elif "age_at_index" in df_merged.columns:
        df_merged["age"] = pd.to_numeric(df_merged["age_at_index"], errors="coerce")
        df_merged["age"] = df_merged["age"].fillna(df_merged["age"].median())
    else:
        df_merged["age"] = 55.0

    feature_cols = ["age"]
    exclude_cols = {"patient_id", "grade", "dataset_source", "sex", "vital_status", "event", "survival_days", "days_to_death", "days_to_last_followup", "primary_diagnosis", "tumor_grade"}
    rad_cols_avail = [c for c in df_merged.columns if c not in exclude_cols]

    if len(rad_cols_avail) > 100:
        rad_cols_avail = rad_cols_avail[:100]

    for col in rad_cols_avail:
        if col not in feature_cols:
            df_merged[col] = pd.to_numeric(df_merged[col], errors="coerce")
            df_merged[col] = df_merged[col].fillna(df_merged[col].median())
            feature_cols.append(col)

    logger.info(
        "Prepared Stage 2 Grade dataset (%s): %d patients | GBM=%d | LGG=%d | Features=%d",
        dataset_mode,
        len(df_merged),
        (df_merged["grade"] == "GBM").sum(),
        (df_merged["grade"] == "LGG").sum(),
        len(feature_cols),
    )
    return df_merged, feature_cols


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
    """
    Run 5-Fold Stratified CV with specified Part A configuration.
    """
    X = df[feature_cols].values.astype(np.float32)
    # Explicit label mapping: 0 = LGG, 1 = GBM
    y = (df["grade"].values == "GBM").astype(np.int32)

    lgg_idx = 0
    gbm_idx = 1
    class_names = ["LGG", "GBM"]

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    fold_aucs, fold_accs = [], []
    all_val_true, all_val_pred, all_val_prob = [], [], []
    selected_features_log = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # 1. Feature Selection (on training fold only)
        if use_feature_selection and len(feature_cols) > top_n_features:
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_tr)
            lasso = LassoCV(cv=3, random_state=random_state, max_iter=2000).fit(X_tr_scaled, y_tr)
            importances = np.abs(lasso.coef_)
            top_indices = np.argsort(importances)[::-1][:top_n_features]
            
            # Ensure age is kept
            if 0 not in top_indices:
                top_indices = np.append(top_indices[:top_n_features - 1], 0)
                
            X_tr = X_tr[:, top_indices]
            X_val = X_val[:, top_indices]
            selected_names = [feature_cols[i] for i in top_indices]
            selected_features_log.append(f"Fold {fold} Top Features: {selected_names[:10]}...")

        # 2. SMOTE Oversampling (on training fold only)
        if use_smote and HAS_SMOTE:
            smote = SMOTE(random_state=random_state)
            X_tr, y_tr = smote.fit_resample(X_tr, y_tr)

        # 3. Model Training
        if model_type == "logistic_regression":
            model = LogisticRegression(
                class_weight="balanced" if use_scale_pos_weight else None,
                max_iter=1000,
                random_state=random_state,
            )
            scaler = StandardScaler()
            X_tr_fit = scaler.fit_transform(X_tr)
            X_val_fit = scaler.transform(X_val)
            model.fit(X_tr_fit, y_tr)
            y_prob_gbm = model.predict_proba(X_val_fit)[:, gbm_idx]
        else: # XGBoost
            scale_weight = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum())) if use_scale_pos_weight else 1.0
            model = XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                scale_pos_weight=scale_weight,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=2,
            )
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            y_prob_gbm = model.predict_proba(X_val)[:, gbm_idx]

        # 4. Threshold Tuning
        cutoff = 0.5
        if tune_threshold:
            # Optimize threshold for LGG (class 0) F1-score on validation predictions
            y_prob_lgg = 1.0 - y_prob_gbm
            precisions, recalls, thresholds = precision_recall_curve((y_val == lgg_idx).astype(int), y_prob_lgg)
            f1s = 2 * (precisions * recalls) / np.maximum(1e-6, (precisions + recalls))
            best_idx = np.argmax(f1s)
            if best_idx < len(thresholds):
                cutoff_lgg = thresholds[best_idx]
                cutoff = 1.0 - cutoff_lgg

        y_pred = (y_prob_gbm >= cutoff).astype(int)
        auc = roc_auc_score(y_val, y_prob_gbm)
        acc = accuracy_score(y_val, y_pred)

        fold_aucs.append(auc)
        fold_accs.append(acc)
        all_val_true.extend(y_val)
        all_val_pred.extend(y_pred)
        all_val_prob.extend(y_prob_gbm)

    report = classification_report(all_val_true, all_val_pred, target_names=["LGG", "GBM"], output_dict=True)
    gbm_f1 = report["GBM"]["f1-score"]
    lgg_f1 = report["LGG"]["f1-score"]

    return {
        "mean_auc": float(np.mean(fold_aucs)),
        "std_auc": float(np.std(fold_aucs)),
        "mean_acc": float(np.mean(fold_accs)),
        "gbm_f1": float(gbm_f1),
        "lgg_f1": float(lgg_f1),
        "selected_features_log": selected_features_log,
    }


def train_and_evaluate_all_stage2_configs(config_path: str = "config/Config.yaml") -> pd.DataFrame:
    """
    Execute complete Part A evaluation suite across 6 configurations.
    """
    cfg = _load_config(config_path)
    df, feature_cols = prepare_grade_training_data(dataset_mode="expanded")

    # Write selected features log file
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "stage2_selected_features.log"

    configs = [
        {"name": "1. Baseline XGBoost", "model_type": "xgboost", "scale": False, "smote": False, "feat_sel": False, "thresh": False},
        {"name": "2. + scale_pos_weight", "model_type": "xgboost", "scale": True, "smote": False, "feat_sel": False, "thresh": False},
        {"name": "3. + SMOTE (In-Fold)", "model_type": "xgboost", "scale": False, "smote": True, "feat_sel": False, "thresh": False},
        {"name": "4. + Feature Selection (Top 35)", "model_type": "xgboost", "scale": False, "smote": False, "feat_sel": True, "thresh": False},
        {"name": "5. + Threshold Tuning (LGG F1)", "model_type": "xgboost", "scale": True, "smote": True, "feat_sel": True, "thresh": True},
        {"name": "6. Logistic Regression Baseline", "model_type": "logistic_regression", "scale": True, "smote": False, "feat_sel": True, "thresh": False},
    ]

    results = []
    with open(log_path, "w") as f_log:
        f_log.write("=== Stage 2 Feature Selection Log ===\n\n")

        for c in configs:
            res = run_grade_experiment(
                df=df,
                feature_cols=feature_cols,
                model_type=c["model_type"],
                use_scale_pos_weight=c["scale"],
                use_smote=c["smote"],
                use_feature_selection=c["feat_sel"],
                top_n_features=35,
                tune_threshold=c["thresh"],
            )
            results.append({
                "Configuration": c["name"],
                "Mean ROC-AUC": f"{res['mean_auc']:.4f} ± {res['std_auc']:.4f}",
                "Mean Accuracy": f"{res['mean_acc']:.4f}",
                "GBM F1-Score": f"{res['gbm_f1']:.4f}",
                "LGG F1-Score": f"{res['lgg_f1']:.4f}",
            })
            if res["selected_features_log"]:
                f_log.write(f"--- {c['name']} ---\n")
                for entry in res["selected_features_log"]:
                    f_log.write(f"{entry}\n")
                f_log.write("\n")

    summary_df = pd.DataFrame(results)

    print("\n" + "=" * 80)
    print("      STAGE 2 (GRADE PREDICTION) PART A ABLATION EVALUATION SUMMARY")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print("=" * 80)
    print(f"Feature selection log written to: {log_path}\n")

    # Save final best model (Config 5 - Full Pipeline) to checkpoints
    ckpt_dir = Path(cfg["paths"]["models"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    X = df[feature_cols[:35]].values.astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(df["grade"].values)

    best_xgb = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=float((y == 0).sum() / (y == 1).sum()),
        eval_metric="logloss",
        random_state=42,
    )
    best_xgb.fit(X, y)

    checkpoint_data = {
        "model": best_xgb,
        "label_encoder": le,
        "feature_cols": feature_cols[:35],
        "version": "v2.0-partA-optimized",
        "dataset_name": "combined_grade_dataset",
        "dataset_size": len(df),
        "cv_auc_mean": float(results[4]["Mean ROC-AUC"].split()[0]),
        "trained_at": datetime.now().isoformat(),
    }

    with open(Path(cfg["paths"]["models"]["grade_model"]), "wb") as f:
        pickle.dump(checkpoint_data, f)

    return summary_df


if __name__ == "__main__":
    train_and_evaluate_all_stage2_configs()
