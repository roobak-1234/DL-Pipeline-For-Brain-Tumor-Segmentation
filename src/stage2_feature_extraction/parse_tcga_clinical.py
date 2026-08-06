"""
TCGA Clinical Data Parser
==========================
Parses the raw TCGA-GBM.gz and TCGA-LGG.gz clinical exports (GDC format)
and produces a clean clinical_labels.csv in data/processed/.

Columns extracted:
  patient_id      — cases.submitter_id  (e.g. TCGA-06-0125)
  grade           — 'GBM' or 'LGG'     (derived from source file)
  vital_status    — 'Alive' or 'Dead'
  days_to_death   — int or NaN
  days_to_last_followup — int or NaN
  survival_days   — max(days_to_death, days_to_last_followup) — used for survival model
  event           — 1 if Dead, 0 if Alive (for RSF)
  age_at_index    — int
  tumor_grade     — G1/G2/G3/G4 raw string from TCGA
  primary_diagnosis — string

Run from neuropriority/ with .venv active:
  python src/stage2_feature_extraction/parse_tcga_clinical.py
"""
from __future__ import annotations

import gzip
import io
import logging
from pathlib import Path

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Column name mapping from GDC export format ───────────────────────────────
COL_MAP = {
    "cases.submitter_id":               "patient_id",
    "demographic.vital_status":         "vital_status",
    "demographic.days_to_death":        "days_to_death",
    "demographic.age_at_index":         "age_at_index",
    "diagnoses.days_to_last_follow_up": "days_to_last_followup",
    "diagnoses.tumor_grade":            "tumor_grade",
    "diagnoses.primary_diagnosis":      "primary_diagnosis",
    "diagnoses.morphology":             "morphology",
}

MISSING_VALUES = {"'--", "--", "Not Reported", "not reported", "unknown", ""}


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _read_gz_tsv(gz_path: Path, label: str) -> pd.DataFrame:
    """Read a gzipped GDC TSV clinical file. Row 0 is metadata, row 1 is headers."""
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        lines = f.readlines()

    # Row 0 is a single-cell project identifier, Row 1 is the real header
    header_line = lines[1].strip()
    data_lines  = lines[2:]                     # actual patient rows

    df = pd.read_csv(
        io.StringIO(header_line + "\n" + "".join(data_lines)),
        sep="\t",
        dtype=str,
        na_values=list(MISSING_VALUES),
        keep_default_na=False,
    )

    # Keep only columns we care about
    available = [c for c in COL_MAP if c in df.columns]
    df = df[available].rename(columns=COL_MAP)
    df["source"] = label       # 'GBM' or 'LGG'
    return df


def parse_and_save(config_path: str = "config/config.yaml") -> pd.DataFrame:
    cfg = _load_config(config_path)
    gbm_path = Path(cfg["paths"]["raw_data"]["tcga_gbm"]) / "TCGA-GBM.gz"
    lgg_path = Path(cfg["paths"]["raw_data"]["tcga_lgg"]) / "TCGA-LGG.gz"
    out_path = Path(cfg["paths"]["processed"]["clinical_labels"])

    logger.info("Reading TCGA-GBM from %s", gbm_path)
    df_gbm = _read_gz_tsv(gbm_path, "GBM")

    logger.info("Reading TCGA-LGG from %s", lgg_path)
    df_lgg = _read_gz_tsv(lgg_path, "LGG")

    df = pd.concat([df_gbm, df_lgg], ignore_index=True)
    logger.info("Combined: %d total rows (GBM=%d, LGG=%d)", len(df), len(df_gbm), len(df_lgg))

    # ── De-duplicate: keep one row per patient_id ─────────────────────────────
    # GDC exports repeat patients across treatment rows — we only need one
    df = df.drop_duplicates(subset=["patient_id"], keep="first")
    logger.info("After dedup: %d unique patients", len(df))

    # ── Build grade label ─────────────────────────────────────────────────────
    # GBM file patients → GBM, LGG file patients → LGG
    df["grade"] = df["source"]

    # ── Build survival fields ─────────────────────────────────────────────────
    df["days_to_death"] = pd.to_numeric(df.get("days_to_death", pd.NA), errors="coerce")
    df["days_to_last_followup"] = pd.to_numeric(df.get("days_to_last_followup", pd.NA), errors="coerce")
    df["age_at_index"] = pd.to_numeric(df.get("age_at_index", pd.NA), errors="coerce")

    # survival_days = days_to_death if dead, else days_to_last_followup
    df["event"] = (df["vital_status"].str.strip().str.lower() == "dead").astype(int)
    df["survival_days"] = df.apply(
        lambda r: r["days_to_death"] if r["event"] == 1 else r["days_to_last_followup"],
        axis=1,
    )

    # ── Drop rows with no survival data (can't use in RSF) ───────────────────
    before = len(df)
    df = df.dropna(subset=["survival_days"])
    logger.info("Dropped %d rows with missing survival_days. Remaining: %d", before - len(df), len(df))

    # ── Final columns ─────────────────────────────────────────────────────────
    keep_cols = [
        "patient_id", "grade", "vital_status", "event",
        "survival_days", "days_to_death", "days_to_last_followup",
        "age_at_index", "tumor_grade", "primary_diagnosis",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].reset_index(drop=True)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved clinical labels → %s  (%d patients)", out_path, len(df))

    # ── Summary stats ─────────────────────────────────────────────────────────
    logger.info("\n%s", df["grade"].value_counts().to_string())
    logger.info("Survival days — median: %.0f, min: %.0f, max: %.0f",
                df["survival_days"].median(),
                df["survival_days"].min(),
                df["survival_days"].max())
    return df


if __name__ == "__main__":
    df = parse_and_save()
    print(df.head(10).to_string())
