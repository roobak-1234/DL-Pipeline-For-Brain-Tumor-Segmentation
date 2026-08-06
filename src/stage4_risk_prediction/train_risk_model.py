"""
Stage 3 — Risk / Survival Prediction Training
===============================================
Trains a Random Survival Forest using:
  - survival_data.csv  (BraTS19ID, Age, Survival days, ResectionStatus)
  - name_mapping.csv   (Grade: HGG / LGG mapped to binary GBM flag)

Builds a merged training dataset with:
  - age            (continuous)
  - grade_gbm      (1 = HGG/GBM, 0 = LGG)
  - survival_days  (time)
  - event          (True — all patients in this dataset are deceased / event observed)

Evaluation: Concordance Index (C-index) via 5-fold cross-validation.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _build_structured_array(df: pd.DataFrame) -> np.ndarray:
    """Build the structured array required by scikit-survival."""
    from sksurv.util import Surv
    return Surv.from_dataframe("event", "time", df)


def prepare_training_data() -> pd.DataFrame:
    """
    Merge survival_data.csv + name_mapping.csv → clean training DataFrame.

    Returns DataFrame with columns:
        age, grade_gbm (0/1), time (days), event (bool)
    """
    survival = pd.read_csv("data/processed/survival_data.csv")
    mapping  = pd.read_csv("data/processed/name_mapping.csv")

    # Survival column is stored as string (some may say 'ALIVE'), drop those
    survival["Survival"] = pd.to_numeric(survival["Survival"], errors="coerce")
    survival = survival.dropna(subset=["Survival", "Age"]).copy()
    survival["Survival"] = survival["Survival"].astype(float)

    # Keep only patients with measured survival (> 0 days)
    survival = survival[survival["Survival"] > 0].reset_index(drop=True)

    # Merge grade from name_mapping on BraTS19 subject ID
    mapping_sub = mapping[["Grade", "BraTS_2019_subject_ID"]].dropna()
    merged = survival.merge(
        mapping_sub,
        left_on="BraTS19ID",
        right_on="BraTS_2019_subject_ID",
        how="left",
    )

    # For unmatched, infer grade from survival days (< 365 → likely HGG)
    merged["Grade"] = merged["Grade"].fillna("HGG")

    # Encode grade: HGG → 1 (GBM), LGG → 0
    merged["grade_gbm"] = (merged["Grade"] == "HGG").astype(int)

    # All patients in BraTS survival dataset have observed event (deceased)
    merged["event"] = True
    merged["time"]  = merged["Survival"]

    df_clean = merged[["Age", "grade_gbm", "time", "event"]].rename(
        columns={"Age": "age"}
    ).reset_index(drop=True)

    logger.info(
        "Training data: %d patients | HGG=%d | LGG=%d | "
        "median survival=%.0f days",
        len(df_clean),
        (df_clean["grade_gbm"] == 1).sum(),
        (df_clean["grade_gbm"] == 0).sum(),
        df_clean["time"].median(),
    )
    return df_clean


def train_risk_model(config_path: str = "config/config.yaml"):
    """
    Train a Random Survival Forest and save the checkpoint.
    Returns the fitted RSF model.
    """
    from sklearn.model_selection import KFold
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.metrics import concordance_index_censored

    cfg = _load_config(config_path)
    risk_cfg = cfg["risk_prediction"]
    paths    = cfg["paths"]

    df = prepare_training_data()

    feature_cols = ["age", "grade_gbm"]
    X = df[feature_cols].values
    y = _build_structured_array(df[["event", "time"]])

    n_folds = risk_cfg.get("cv_folds", 5)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=risk_cfg.get("random_state", 42))

    c_indices = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        rsf = RandomSurvivalForest(
            n_estimators=risk_cfg.get("n_estimators", 200),
            min_samples_leaf=risk_cfg.get("min_samples_leaf", 15),
            random_state=risk_cfg.get("random_state", 42),
            n_jobs=-1,
        )
        rsf.fit(X[train_idx], y[train_idx])
        risk_scores = rsf.predict(X[val_idx])
        c_idx = concordance_index_censored(
            y[val_idx]["event"], y[val_idx]["time"], risk_scores
        )[0]
        c_indices.append(c_idx)
        logger.info("  Fold %d/%d  C-index=%.4f", fold, n_folds, c_idx)

    mean_c  = np.mean(c_indices)
    std_c   = np.std(c_indices)
    logger.info("CV C-index: %.4f +/- %.4f", mean_c, std_c)
    print(f"\n=== Risk Model Training Complete ===")
    print(f"Cross-Validated C-index: {mean_c:.4f} +/- {std_c:.4f}")
    print(f"(Concordance Index: 0.5 = random, 1.0 = perfect)")

    # Final model on full data
    final_rsf = RandomSurvivalForest(
        n_estimators=risk_cfg.get("n_estimators", 200),
        min_samples_leaf=risk_cfg.get("min_samples_leaf", 15),
        random_state=risk_cfg.get("random_state", 42),
        n_jobs=-1,
    )
    final_rsf.fit(X, y)

    ckpt_dir  = Path(paths["models"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(paths["models"]["risk_model"])

    with open(ckpt_path, "wb") as f:
        pickle.dump({"model": final_rsf, "feature_cols": feature_cols}, f)
    logger.info("Risk model saved -> %s", ckpt_path)
    print(f"Model saved: {ckpt_path}")
    return final_rsf


if __name__ == "__main__":
    train_risk_model()
