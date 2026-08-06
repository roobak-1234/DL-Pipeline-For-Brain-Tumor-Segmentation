"""
Stage 3 — XGBoost Grade Prediction Training
============================================
Trains an XGBoost classifier to predict tumor grade (LGG vs GBM)
from radiomic features extracted in Stage 2.

Evaluation uses stratified k-fold cross-validation.
Final model is saved to models/checkpoints/Grade_XGB.pkl.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_grade_model(config_path: str = "config/config.yaml") -> XGBClassifier:
    """
    Load radiomic features + grade labels, run k-fold CV, train final model.

    Grade labels are derived from BraTS seg masks (ET presence = GBM).
    No TCGA merge needed — BraTS IDs differ from TCGA IDs.

    Returns
    -------
    model : fitted XGBClassifier
    """
    cfg = _load_config(config_path)
    grade_cfg = cfg["grade_prediction"]
    paths = cfg["paths"]

    # ── Load data ──────────────────────────────────────────────
    # Grade labels live inside Radiomic_Features.csv (assigned from BraTS
    # seg masks during extraction — no TCGA merge needed here since
    # BraTS patient IDs do not appear in TCGA Clinical_Labels.csv)
    features_path = Path(paths["processed"]["radiomic_features"])

    if not features_path.exists():
        raise FileNotFoundError(
            f"Radiomic features not found: {features_path}\n"
            "Run: python src/stage2_feature_extraction/extract_brats_radiomics.py"
        )

    df = pd.read_csv(features_path)

    if "grade" not in df.columns:
        raise ValueError("'grade' column missing from Radiomic_Features.csv")

    logger.info(
        "Loaded %d patients  |  GBM=%d  LGG=%d",
        len(df),
        (df["grade"] == "GBM").sum(),
        (df["grade"] == "LGG").sum(),
    )

    # Drop non-feature columns
    drop_cols = {"patient_id", "grade", "et_voxels"}
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].values.astype(float)

    le = LabelEncoder()
    y = le.fit_transform(df["grade"].values)   # LGG=0, GBM=1
    logger.info("Classes: %s", list(le.classes_))

    # ── Stratified K-Fold cross-validation ────────────────────
    n_folds = grade_cfg["cv_folds"]
    skf = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=grade_cfg["random_state"],
    )

    fold_aucs: list[float] = []
    all_val_true: list[np.ndarray] = []
    all_val_pred: list[np.ndarray] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        fold_model = XGBClassifier(
            n_estimators=grade_cfg["n_estimators"],
            max_depth=grade_cfg["max_depth"],
            learning_rate=grade_cfg["learning_rate"],
            eval_metric="logloss",
            random_state=grade_cfg["random_state"],
        )
        fold_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

        y_prob = fold_model.predict_proba(X_val)[:, 1]
        y_pred = fold_model.predict(X_val)
        auc = roc_auc_score(y_val, y_prob)
        fold_aucs.append(auc)
        all_val_true.extend(y_val)
        all_val_pred.extend(y_pred)
        logger.info("  Fold %d/%d  AUC=%.4f", fold, n_folds, auc)

    mean_auc = np.mean(fold_aucs)
    std_auc  = np.std(fold_aucs)
    logger.info("─" * 50)
    logger.info("CV AUC: %.4f ± %.4f  (honest, not cherry-picked)", mean_auc, std_auc)
    logger.info("\nClassification report (out-of-fold predictions):\n%s",
                classification_report(
                    all_val_true, all_val_pred,
                    target_names=le.classes_,
                    zero_division=0,
                ))

    # ── Train final model on all data ─────────────────────────
    final_model = XGBClassifier(
        n_estimators=grade_cfg["n_estimators"],
        max_depth=grade_cfg["max_depth"],
        learning_rate=grade_cfg["learning_rate"],
        eval_metric="logloss",
        random_state=grade_cfg["random_state"],
    )
    final_model.fit(X, y, verbose=False)
    logger.info("Final model trained on all %d samples.", len(df))

    # ── Save checkpoint ───────────────────────────────────────
    ckpt_dir = Path(paths["models"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(paths["models"]["grade_model"])
    with open(ckpt_path, "wb") as f:
        pickle.dump({
            "model": final_model,
            "label_encoder": le,
            "feature_cols": feature_cols,
            "cv_auc_mean": mean_auc,
            "cv_auc_std": std_auc,
        }, f)
    logger.info("Saved grade model → %s", ckpt_path)
    return final_model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_grade_model()
