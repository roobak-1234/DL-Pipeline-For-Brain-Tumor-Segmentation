"""
NeuroScan - Evaluation of all model stages (every number is computed, none are hard-coded)
========================================================================================
  - Stage 1: pretrained SegResNet Dice on local BraTS 2024 scans + MC Dropout uncertainty check
  - Stage 2: XGBoost grade prediction, patient-grouped 5-fold CV
  - Stage 3: survival models, 5-fold CV C-index

Run from NeuroScan/:
  python evaluate_all_metrics.py                  # stages 2-3 live, stage 1 from saved results
  python evaluate_all_metrics.py --stage1 --n 38 --passes 8   # (re)run stage 1 (slow on CPU, resumable)

Stage 1 notes
  BraTS 2024 GLI labels: 1 = NETC, 2 = SNFH (edema), 3 = ET, 4 = resection cavity (not tumour).
  Regions: WT = {1,2,3}, TC = {1,3}, ET = {3}. Prediction labels from run_inference: 2 = edema, 1 = core, 4 = ET.
  One scan per patient (first timepoint). Results: reports/stage1_real_dice_uncertainty.csv
"""
from __future__ import annotations

import argparse
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(message)s")

CONFIG = "config/Config.yaml"
STAGE1_CSV = Path("reports/stage1_real_dice_uncertainty.csv")


# ── Stage 1 ───────────────────────────────────────────────────────────────────
def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else 1.0


def region_dice(pred: np.ndarray, gt: np.ndarray) -> dict:
    return {
        "dice_wt": dice(np.isin(pred, [1, 2, 4]), np.isin(gt, [1, 2, 3])),
        "dice_tc": dice(np.isin(pred, [1, 4]), np.isin(gt, [1, 3])),
        "dice_et": dice(pred == 4, gt == 3),
    }


def _model_input(scan_paths: dict):
    # Same preprocessing as run_inference / pipeline: per-modality non-zero z-score, order t1c, t1, t2, flair.
    import nibabel as nib
    import torch
    arrs = []
    for k in ["t1c", "t1", "t2", "flair"]:
        a = np.asarray(nib.load(scan_paths[k]).dataobj, dtype=np.float32)
        nz = a > 0
        if nz.any() and a[nz].std() > 1e-8:
            a[nz] = (a[nz] - a[nz].mean()) / a[nz].std()
        arrs.append(torch.from_numpy(a))
    return torch.stack(arrs).unsqueeze(0)


def run_stage1(n: int, passes: int) -> None:
    import nibabel as nib
    import yaml
    from src.stage1_segmentation.inference import brats2024_scan_paths, run_inference
    from src.stage1_segmentation.load_pretrained import load_monai_bundle
    from src.stage1_segmentation.uncertainty import mc_dropout_uncertainty, tumour_uncertainty

    cfg = yaml.safe_load(open(CONFIG))
    root = Path(cfg["paths"].get("raw_data", {}).get("brats2024", "data/raw/brats2024"))
    first_scans = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        first_scans.setdefault(d.name.rsplit("-", 1)[0], d)

    done = pd.read_csv(STAGE1_CSV) if STAGE1_CSV.exists() else pd.DataFrame(columns=["case"])
    rows = done.to_dict("records")
    model = load_monai_bundle(CONFIG)
    cfg["segmentation"]["mc_dropout_passes"] = passes
    tmp_cfg = Path("tmp/eval_config.yaml")
    tmp_cfg.parent.mkdir(exist_ok=True)
    yaml.safe_dump(cfg, open(tmp_cfg, "w"))

    for case_dir in list(first_scans.values())[:n]:
        if case_dir.name in set(done["case"]):
            continue
        t0 = time.time()
        paths = brats2024_scan_paths(case_dir)
        gt = np.asarray(nib.load(next(case_dir.glob("*-seg.nii*"))).dataobj).astype(np.int16)
        pred, _ = run_inference(model, paths, CONFIG)
        row = {"case": case_dir.name, **region_dice(pred, gt)}
        if passes > 0:
            _, ent = mc_dropout_uncertainty(model, _model_input(paths), str(tmp_cfg))
            row["tumour_uncertainty"] = tumour_uncertainty(ent, pred)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        pd.DataFrame(rows).to_csv(STAGE1_CSV, index=False)
        print(row, flush=True)


def evaluate_stage1() -> None:
    print("\n" + "=" * 70)
    print(" STAGE 1 -- SEGMENTATION (pretrained MONAI SegResNet) on local BraTS 2024")
    print("=" * 70)
    if not STAGE1_CSV.exists():
        print("  No results yet. Run: python evaluate_all_metrics.py --stage1")
        return
    df = pd.read_csv(STAGE1_CSV)
    print(f"  * Patients (one scan each)       : {len(df)}")
    for k, name in [("dice_wt", "Whole Tumor"), ("dice_tc", "Tumor Core"), ("dice_et", "Enhancing Tumor")]:
        print(f"  * {name:<17} Dice          : {df[k].mean():.4f} +/- {df[k].std():.4f}")
    print(f"  * Mean Dice (3 regions)          : {df[['dice_wt', 'dice_tc', 'dice_et']].mean().mean():.4f}")
    print("  * Published pre-operative values : WT 0.9026 | TC 0.8559 | ET 0.7905 (MONAI bundle, not post-treatment)")
    if "tumour_uncertainty" in df and len(df) >= 5:
        from scipy.stats import spearmanr
        rho, p = spearmanr(df["tumour_uncertainty"], df["dice_wt"])
        print(f"  * Spearman(uncertainty, WT Dice) : {rho:.3f} (p={p:.3f}); negative = uncertainty flags worse cases")
        print(f"  * Uncertainty quartiles          : {df['tumour_uncertainty'].quantile([.25, .5, .75]).round(4).tolist()}")


# ── Stage 2 ───────────────────────────────────────────────────────────────────
def evaluate_stage2() -> None:
    from src.stage3_grade_prediction.train_grade_model import prepare_grade_training_data, run_grade_experiment
    print("\n" + "=" * 70)
    print(" STAGE 2 -- GRADE PREDICTION (XGBoost, patient-grouped 5-fold CV)")
    print("=" * 70)
    df, cols = prepare_grade_training_data("radiomics")
    r = run_grade_experiment(df, cols[1:], use_scale_pos_weight=True)   # deployed config: radiomics, no age
    print(f"  * Scans / patients               : {len(df)} / {df['subject_id'].nunique()}")
    print(f"  * ROC-AUC                        : {r['mean_auc']:.4f} +/- {r['std_auc']:.4f}")
    print(f"  * Accuracy                       : {r['mean_acc']:.4f}")
    print(f"  * GBM F1 / LGG F1                : {r['gbm_f1']:.4f} / {r['lgg_f1']:.4f}")
    df_age, age_cols = prepare_grade_training_data("age_only")
    a = run_grade_experiment(df_age, age_cols)
    print(f"  * Age-only baseline ({len(df_age)} scans)  : ROC-AUC {a['mean_auc']:.4f} +/- {a['std_auc']:.4f}")
    print("  Full ablation: python -m src.stage3_grade_prediction.train_grade_model")


# ── Stage 3 ───────────────────────────────────────────────────────────────────
def evaluate_stage3() -> None:
    from src.stage4_risk_prediction.train_risk_model import prepare_risk_training_data, run_survival_experiment
    print("\n" + "=" * 70)
    print(" STAGE 3 -- SURVIVAL RISK (Random Survival Forest, 5-fold CV)")
    print("=" * 70)
    df, cols = prepare_risk_training_data()
    r = run_survival_experiment(df, cols, model_type="rsf", cv_scheme="5fold")
    print(f"  * Patients / events              : {len(df)} / {int(df['event'].sum())}")
    print(f"  * Harrell's C-index              : {r['range_str']}")
    print("  Full ablation incl. UPenn radiomics: python -m src.stage4_risk_prediction.train_risk_model")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", action="store_true", help="run the (slow) stage 1 evaluation before reporting")
    ap.add_argument("--n", type=int, default=38, help="stage 1: number of patients")
    ap.add_argument("--passes", type=int, default=8, help="stage 1: MC Dropout passes (0 = Dice only)")
    args = ap.parse_args()
    if args.stage1:
        run_stage1(args.n, args.passes)
    evaluate_stage1()
    evaluate_stage2()
    evaluate_stage3()
