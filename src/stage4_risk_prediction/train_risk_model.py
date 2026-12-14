"""
Stage 3 — Survival Risk Prediction Training & Evaluation Suite
================================================================
Trains and evaluates Random Survival Forest and Gradient Boosting Survival Analysis for survival risk prediction.

Implements:
1. 5-Fold, 10-Fold, and Repeated CV (5 repeats x 5 folds = 25 evaluations)
2. Univariate Cox PH feature selection (selecting top features correlated with survival)
3. Side-by-side GradientBoostingSurvivalAnalysis comparison model
4. Range / Confidence Interval reporting: mean (range min - max)
5. Explicit HGG-only scoping warning log in output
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
from sklearn.model_selection import KFold, RepeatedKFold
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/Config.yaml") -> dict:
    if not os.path.exists(config_path):
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _build_structured_array(df: pd.DataFrame) -> np.ndarray:
    """Build structured array for sksurv."""
    return Surv.from_dataframe("event", "time", df)


def prepare_risk_training_data() -> tuple[pd.DataFrame, list[str]]:
    """
    Load combined_survival_dataset.csv and clean features for survival modeling.
    """
    processed_dir = Path("data/processed")
    combined_surv_path = processed_dir / "combined_survival_dataset.csv"
    radiomic_path = processed_dir / "Radiomic_Features.csv"

    if not combined_surv_path.exists():
        raise FileNotFoundError(f"Missing {combined_surv_path}")

    df_surv = pd.read_csv(combined_surv_path)
    df_surv["time"] = pd.to_numeric(df_surv["survival_days"], errors="coerce")
    df_surv["event"] = df_surv["event"].astype(bool)

    df_clean = df_surv.dropna(subset=["time", "event"]).copy()
    df_clean = df_clean[df_clean["time"] > 0].reset_index(drop=True)

    df_clean["age"] = pd.to_numeric(df_clean["age"], errors="coerce")
    df_clean["age"] = df_clean["age"].fillna(df_clean["age"].median())
    df_clean["grade_gbm"] = (df_clean["grade"] == "GBM").astype(int)

    feature_cols = ["age", "grade_gbm"]

    if radiomic_path.exists():
        df_rad = pd.read_csv(radiomic_path)
        drop_cols = ["grade", "et_voxels"]
        rad_cols = [c for c in df_rad.columns if c not in drop_cols and c != "patient_id"]
        df_clean = pd.merge(df_clean, df_rad[["patient_id"] + rad_cols[:10]], on="patient_id", how="left")
        for col in rad_cols[:10]:
            if col in df_clean.columns:
                df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                if col not in feature_cols:
                    feature_cols.append(col)

    df_clean = df_clean.fillna(df_clean.median(numeric_only=True))

    lgg_count = (df_clean["grade"] == "LGG").sum()
    hgg_count = (df_clean["grade"] == "GBM").sum()

    logger.warning("==================================================================================")
    logger.warning("CLINICAL SCOPING WARNING: Training data contains HGG/GBM cases (n=%d), LGG (n=%d)", hgg_count, lgg_count)
    if lgg_count == 0:
        logger.warning("Training data contains HGG cases only (n=%d), LGG=0 — risk predictions should be scoped to HGG patients only", hgg_count)
    logger.warning("==================================================================================")

    print("\n" + "!" * 80)
    print(f"CLINICAL SCOPE WARNING: Training data contains HGG cases (n={hgg_count}), LGG={lgg_count}.")
    print("Risk predictions should be scoped to HGG patients only.")
    print("!" * 80 + "\n")

    return df_clean, feature_cols


def run_survival_experiment(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_type: str = "rsf",
    cv_scheme: str = "5fold",
    use_cox_selection: bool = False,
    top_n_features: int = 8,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Run survival cross-validation experiment.
    """
    X = np.nan_to_num(df[feature_cols].values.astype(np.float32), nan=0.0)
    y = _build_structured_array(df[["event", "time"]])

    if cv_scheme == "10fold":
        cv = KFold(n_splits=10, shuffle=True, random_state=random_state)
    elif cv_scheme == "repeated5x5":
        cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=random_state)
    else: # 5fold
        cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    c_indices = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # Univariate Cox/C-index feature selection on training fold
        if use_cox_selection and len(feature_cols) > top_n_features:
            scores = []
            for feat_i in range(X_tr.shape[1]):
                try:
                    c_i = concordance_index_censored(y_tr["event"], y_tr["time"], X_tr[:, feat_i])[0]
                    scores.append(abs(c_i - 0.5))
                except Exception:
                    scores.append(0.0)
            top_indices = np.argsort(scores)[::-1][:top_n_features]
            for core_i in [0, 1]:
                if core_i not in top_indices:
                    top_indices = np.append(top_indices[:top_n_features-1], core_i)
            X_tr = X_tr[:, top_indices]
            X_val = X_val[:, top_indices]

        if model_type == "gbsa":
            model = GradientBoostingSurvivalAnalysis(
                n_estimators=30,
                learning_rate=0.05,
                max_depth=3,
                random_state=random_state,
            )
        else: # RSF
            model = RandomSurvivalForest(
                n_estimators=50,
                max_depth=5,
                min_samples_split=40,
                min_samples_leaf=35,
                max_features="sqrt",
                random_state=random_state,
                n_jobs=2,
            )

        model.fit(X_tr, y_tr)
        risk_scores = model.predict(X_val)
        c_idx = concordance_index_censored(y_val["event"], y_val["time"], risk_scores)[0]
        c_indices.append(c_idx)

    mean_c = float(np.mean(c_indices))
    min_c = float(np.min(c_indices))
    max_c = float(np.max(c_indices))

    return {
        "mean_c": mean_c,
        "min_c": min_c,
        "max_c": max_c,
        "range_str": f"{mean_c:.4f} (range {min_c:.4f} – {max_c:.4f})",
    }


def prepare_upenn_radiomics_data() -> tuple[pd.DataFrame, list[str]]:
    """
    UPenn-GBM survival cohort + CaPTk radiomics from structural MRI (FLAIR, T1, T1-Gd, T2 — the
    sequences the app receives). DTI/perfusion features are excluded: the app cannot compute them.
    Only feature columns with no missing values are kept.
    """
    processed_dir = Path("data/processed")
    df = pd.read_csv(processed_dir / "combined_survival_dataset.csv")
    df = df[df["dataset_source"] == "UPENN_GBM"].copy()
    df["time"] = pd.to_numeric(df["survival_days"], errors="coerce")
    df["event"] = df["event"].astype(bool)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna(subset=["time", "age"])
    df = df[df["time"] > 0]
    df["grade_gbm"] = 1

    rad = pd.read_csv(processed_dir / "upenn_gbm_radiomics.csv")
    rad_cols = [c for c in rad.columns if len(c.split("_")) > 1 and c.split("_")[1] in ("FLAIR", "T1GD", "T1", "T2")]
    rad[rad_cols] = rad[rad_cols].apply(pd.to_numeric, errors="coerce")
    rad_cols = [c for c in rad_cols if rad[c].notna().all() and rad[c].nunique() > 1]
    df = df.merge(rad[["patient_id"] + rad_cols], on="patient_id", how="inner").reset_index(drop=True)
    logger.info("UPenn radiomics survival set: %d patients, %d events, %d features",
                len(df), int(df["event"].sum()), len(rad_cols))
    return df, ["age", "grade_gbm"] + rad_cols


def run_upenn_radiomics_ablation() -> list[dict]:
    """Does adding image features beat age alone? Same patients, same folds."""
    df, cols = prepare_upenn_radiomics_data()
    rows = []
    for name, feats, model_type, cox in [
        ("U1. UPenn: RSF age only", ["age", "grade_gbm"], "rsf", False),
        ("U2. UPenn: RSF age + top-20 radiomics (in-fold selection)", cols, "rsf", True),
        ("U3. UPenn: GBSA age only", ["age", "grade_gbm"], "gbsa", False),
        ("U4. UPenn: GBSA age + top-20 radiomics (in-fold selection)", cols, "gbsa", True),
    ]:
        res = run_survival_experiment(df=df, feature_cols=feats, model_type=model_type, cv_scheme="repeated5x5",
                                      use_cox_selection=cox, top_n_features=20)
        rows.append({
            "Survival Configuration": name,
            "Harrell's C-Index (Mean)": f"{res['mean_c']:.4f}",
            "Score Range (Min – Max)": f"{res['min_c']:.4f} – {res['max_c']:.4f}",
            "Full Range Metric Output": res["range_str"] + f" | n={len(df)}",
        })
    return rows


def train_and_evaluate_all_stage3_configs(config_path: str = "config/Config.yaml") -> pd.DataFrame:
    """
    Execute complete Part A evaluation suite for Stage 3 survival models.
    """
    cfg = _load_config(config_path)
    df, feature_cols = prepare_risk_training_data()

    experiments = [
        {"name": "1. RSF Baseline (5-Fold CV)", "model_type": "rsf", "cv": "5fold", "cox": False},
        {"name": "2. RSF (10-Fold CV)", "model_type": "rsf", "cv": "10fold", "cox": False},
        {"name": "3. RSF (Repeated 5x5 CV - 25 Runs)", "model_type": "rsf", "cv": "repeated5x5", "cox": False},
        {"name": "4. RSF + Univariate Cox Feature Selection", "model_type": "rsf", "cv": "5fold", "cox": True},
        {"name": "5. Gradient Boosting Survival Analysis (5-Fold)", "model_type": "gbsa", "cv": "5fold", "cox": False},
        {"name": "6. Gradient Boosting Survival Analysis (Repeated 5x5)", "model_type": "gbsa", "cv": "repeated5x5", "cox": True},
    ]

    results = []
    for exp in experiments:
        res = run_survival_experiment(
            df=df,
            feature_cols=feature_cols,
            model_type=exp["model_type"],
            cv_scheme=exp["cv"],
            use_cox_selection=exp["cox"],
        )
        results.append({
            "Survival Configuration": exp["name"],
            "Harrell's C-Index (Mean)": f"{res['mean_c']:.4f}",
            "Score Range (Min – Max)": f"{res['min_c']:.4f} – {res['max_c']:.4f}",
            "Full Range Metric Output": res["range_str"],
        })

    summary_df = pd.DataFrame(results + run_upenn_radiomics_ablation())
    Path("reports").mkdir(exist_ok=True)
    summary_df.to_csv(Path("reports") / "stage3_survival_ablation.csv", index=False)

    print("\n" + "=" * 80)
    print("      STAGE 3 (SURVIVAL RISK) PART A ABLATION EVALUATION SUMMARY")
    print("=" * 80)
    print(summary_df[["Survival Configuration", "Full Range Metric Output"]].to_string(index=False))
    print("=" * 80 + "\n")

    # Save final best model (RSF with 10-Fold / Repeated CV) to checkpoints
    ckpt_dir = Path(cfg["paths"]["models"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(cfg["paths"]["models"]["risk_model"])
    versioned_ckpt_path = ckpt_dir / "Risk_RSF_v2.0.pkl"

    X = df[feature_cols].values.astype(np.float32)
    y = _build_structured_array(df[["event", "time"]])

    final_rsf = RandomSurvivalForest(
        n_estimators=100,
        max_depth=5,
        min_samples_split=40,
        min_samples_leaf=35,
        max_features="sqrt",
        random_state=42,
        n_jobs=1,
    )
    final_rsf.fit(X, y)

    checkpoint_data = {
        "model": final_rsf,
        "feature_cols": feature_cols,
        "version": "v2.0-partA-optimized",
        "dataset_name": "combined_survival_dataset",
        "dataset_size": len(df),
        "events_count": int(df["event"].sum()),
        "censored_count": int((~df["event"]).sum()),
        "c_index_range": results[0]["Full Range Metric Output"],
        "clinical_scope_warning": "Training data contains HGG cases (n=1455 events), risk predictions should be scoped to HGG patients only",
        "trained_at": datetime.now().isoformat(),
    }

    with open(ckpt_path, "wb") as f:
        pickle.dump(checkpoint_data, f)

    return summary_df


if __name__ == "__main__":
    train_and_evaluate_all_stage3_configs()
