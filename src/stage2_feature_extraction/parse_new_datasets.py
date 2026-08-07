"""
Parse and Combine New Datasets for Stage 2 (Grade) and Stage 3 (Risk) Models
=============================================================================
Processes and standardizes 7 newly added datasets:
1. BraTs GLI.zip (1,810 patients -> Grade labels: GBM vs LGG)
2. ivygap_metadata.csv (41 patients -> Grade + Survival labels)
3. radiomic_features_CaPTk.zip (66 CSV files, 611 UPENN patients -> Radiomic features)
4. UPENN-GBM_clinical_info_v2.1.csv (671 patients -> Clinical + Survival labels)
5. UPENN-GBM_data_availability.csv (Data availability matrix)
6. survival_data (1).csv & survival_data.csv (163 patients -> BraTS survival data)

Outputs cleaned CSVs into data/processed/:
- data/processed/brats_gli_cleaned.csv
- data/processed/ivygap_cleaned.csv
- data/processed/upenn_gbm_clinical.csv
- data/processed/upenn_gbm_radiomics.csv
- data/processed/brats_survival_cleaned.csv
- data/processed/combined_grade_dataset.csv
- data/processed/combined_survival_dataset.csv
"""
from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path("E:/College_assets/Mini and Final Projects/VII SEM/Brain_Tumor_Segmentation/datasets")
PROCESSED_DIR = Path("data/processed")


def _load_config(config_path: str = "config/Config.yaml") -> dict:
    if not os.path.exists(config_path):
        config_path = "config/config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def parse_brats_gli(zip_path: Path) -> pd.DataFrame:
    """Parse BraTS GLI metadata excel inside zipfile."""
    logger.info("Parsing BraTs GLI.zip: %s", zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as z:
        with zipfile.ZipFile(z.open("BraTS-PTG supplementary demographic information and metadata.xlsx")) as xz:
            s_tree = ET.fromstring(xz.read("xl/sharedStrings.xml"))
            strings = [
                "".join(node.itertext())
                for node in s_tree.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si")
            ]

            ws_tree = ET.fromstring(xz.read("xl/worksheets/sheet1.xml"))
            sheet_data = ws_tree.find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheetData")

            rows = []
            for r in sheet_data.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row"):
                row = [None] * 15
                for c in r.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c"):
                    cell_ref = c.attrib.get("r")
                    col_letter = "".join(filter(str.isalpha, cell_ref))
                    col_idx = 0
                    for char in col_letter:
                        col_idx = col_idx * 26 + (ord(char.upper()) - ord("A")) + 1
                    col_idx -= 1

                    t = c.attrib.get("t")
                    v = c.find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v")
                    val = v.text if v is not None else None
                    if t == "s" and val is not None:
                        val = strings[int(val)]
                    row[col_idx] = val
                rows.append(row)

    df = pd.DataFrame(rows).dropna(how="all", axis=1)
    headers = df.iloc[0].values
    df = df.iloc[1:].copy()
    df.columns = [str(h).strip() for h in headers]

    # Map Glioma type to binary grade: GBM vs LGG
    # Glioblastoma -> GBM, Oligodendroglioma / Astrocytoma -> LGG
    glioma_col = "Glioma type"
    df["grade"] = np.nan
    df.loc[df[glioma_col] == "Glioblastoma", "grade"] = "GBM"
    df.loc[df[glioma_col].isin(["Oligodendroglioma", "Astrocytoma"]), "grade"] = "LGG"

    # Filter out Glioma NOS and unknown grade
    df_clean = df.dropna(subset=["grade"]).copy()
    df_clean["age"] = pd.to_numeric(df_clean["Patient's Age"], errors="coerce")
    df_clean = df_clean.rename(columns={"BraTS Subject ID": "patient_id", "Patient's Sex": "sex"})
    df_clean["dataset_source"] = "BraTS_GLI"

    logger.info(
        "Parsed BraTS GLI: %d samples with grade labels (GBM=%d, LGG=%d)",
        len(df_clean),
        (df_clean["grade"] == "GBM").sum(),
        (df_clean["grade"] == "LGG").sum(),
    )
    return df_clean[["patient_id", "grade", "age", "sex", "dataset_source"]]


def parse_ivygap(csv_path: Path) -> pd.DataFrame:
    """Parse IvyGAP metadata CSV."""
    logger.info("Parsing IvyGAP metadata: %s", csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")

    df = pd.read_csv(csv_path)

    # Histopathology: all are High-Grade / GBM or Anaplastic Astrocytoma Gr III/IV
    df["grade"] = "GBM"

    # Survival days & event
    df["survival_days"] = pd.to_numeric(df["survival_days"], errors="coerce")
    df["event"] = 1  # Deceased due to tumor progression or observed mortality
    # Patients alive or missing survival_days
    df.loc[df["survival_days"].isna(), "event"] = 0

    df["age"] = pd.to_numeric(df["Age"], errors="coerce")
    df["sex"] = df["gender"]
    df["patient_id"] = "IVYGAP_" + df["Patient"].astype(str)
    df["dataset_source"] = "IvyGAP"

    logger.info("Parsed IvyGAP: %d patients (%d with valid survival days)", len(df), df["survival_days"].notna().sum())
    return df[["patient_id", "grade", "survival_days", "event", "age", "sex", "dataset_source"]]


def parse_upenn_gbm(captk_zip: Path, clinical_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parse UPENN-GBM clinical info and merge with CaPTk radiomic features.
    Returns (upenn_clinical_df, upenn_radiomics_df).
    """
    logger.info("Parsing UPENN-GBM clinical info & CaPTk radiomics...")
    df_clin = pd.read_csv(clinical_csv)

    df_clin["patient_id"] = df_clin["ID"].astype(str)
    df_clin["grade"] = "GBM"  # All UPENN cohort cases are Glioblastoma

    # Survival days parsing
    df_clin["survival_days"] = pd.to_numeric(df_clin["Survival_from_surgery_days_UPDATED"], errors="coerce")
    
    # Event flag: Deceased = 1, Alive/Censored = 0
    df_clin["event"] = (df_clin["Survival_Status"].str.strip() == "Deceased").astype(int)

    # For alive/censored patients missing survival_days, check Survival_Censor
    df_clin["survival_censor_num"] = pd.to_numeric(df_clin["Survival_Censor"], errors="coerce")
    df_clin["survival_days"] = df_clin["survival_days"].fillna(df_clin["survival_censor_num"])

    df_clin["age"] = pd.to_numeric(df_clin["Age_at_scan_years"], errors="coerce")
    df_clin["sex"] = df_clin["Gender"]
    df_clin["dataset_source"] = "UPENN_GBM"

    # Now parse CaPTk radiomic features
    rad_dfs = []
    with zipfile.ZipFile(captk_zip, "r") as z:
        csv_files = [f for f in z.namelist() if f.endswith(".csv") and "fe_params" not in f]
        for f in csv_files:
            df_sub = pd.read_csv(z.open(f))
            id_col = df_sub.columns[0]
            df_sub = df_sub.rename(columns={id_col: "patient_id"})
            # Prefix feature columns with filename to prevent duplicate column names
            prefix = Path(f).stem.replace("Radiomic_Features_CaPTk_", "")
            feat_cols = {c: f"{prefix}_{c}" for c in df_sub.columns if c != "patient_id"}
            df_sub = df_sub.rename(columns=feat_cols)
            rad_dfs.append(df_sub)

    # Merge all CaPTk CSVs on patient_id
    if rad_dfs:
        df_rad_merged = rad_dfs[0]
        for df_next in rad_dfs[1:]:
            df_rad_merged = pd.merge(df_rad_merged, df_next, on="patient_id", how="outer")
    else:
        df_rad_merged = pd.DataFrame()

    logger.info(
        "Parsed UPENN-GBM: %d clinical records, %d radiomic feature records",
        len(df_clin),
        len(df_rad_merged),
    )
    return df_clin, df_rad_merged


def parse_brats_survival(csv_path: Path) -> pd.DataFrame:
    """Parse BraTS survival CSV dataset."""
    logger.info("Parsing BraTS survival dataset: %s", csv_path)
    df = pd.read_csv(csv_path)

    id_col = "BraTS18ID" if "BraTS18ID" in df.columns else "Brats17ID"
    df["patient_id"] = df[id_col].astype(str)
    df["survival_days"] = pd.to_numeric(df["Survival"], errors="coerce")
    df["age"] = pd.to_numeric(df["Age"], errors="coerce")

    # All BraTS survival subjects are HGG/GBM with observed event
    df["grade"] = "GBM"
    df["event"] = 1
    df["dataset_source"] = "BraTS_Survival"

    df_clean = df.dropna(subset=["survival_days"]).copy()
    logger.info("Parsed BraTS Survival: %d patients with valid survival days", len(df_clean))
    return df_clean[["patient_id", "grade", "survival_days", "event", "age", "dataset_source"]]


def build_and_save_all():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Parse BraTS GLI
    df_brats_gli = parse_brats_gli(BASE_DIR / "BraTs GLI.zip")
    df_brats_gli.to_csv(PROCESSED_DIR / "brats_gli_cleaned.csv", index=False)

    # 2. Parse IvyGAP
    df_ivygap = parse_ivygap(BASE_DIR / "ivygap_metadata.csv")
    df_ivygap.to_csv(PROCESSED_DIR / "ivygap_cleaned.csv", index=False)

    # 3. Parse UPENN-GBM
    df_upenn_clin, df_upenn_rad = parse_upenn_gbm(
        BASE_DIR / "radiomic_features_CaPTk.zip",
        BASE_DIR / "UPENN-GBM_clinical_info_v2.1.csv",
    )
    df_upenn_clin.to_csv(PROCESSED_DIR / "upenn_gbm_clinical.csv", index=False)
    if not df_upenn_rad.empty:
        df_upenn_rad.to_csv(PROCESSED_DIR / "upenn_gbm_radiomics.csv", index=False)

    # 4. Parse BraTS Survival
    df_brats_surv = parse_brats_survival(BASE_DIR / "survival_data (1).csv")
    df_brats_surv.to_csv(PROCESSED_DIR / "brats_survival_cleaned.csv", index=False)

    # 5. Build Combined Grade Dataset (Stage 2)
    # Existing TCGA + BraTS GLI + IvyGAP + UPENN
    existing_grade_path = PROCESSED_DIR / "Clinical_Labels.csv"
    existing_rad_path = PROCESSED_DIR / "Radiomic_Features.csv"

    grade_sources = [df_brats_gli[["patient_id", "grade", "age", "dataset_source"]]]

    if existing_grade_path.exists():
        df_exist = pd.read_csv(existing_grade_path)
        df_exist["dataset_source"] = "TCGA"
        grade_sources.append(df_exist[["patient_id", "grade", "age_at_index", "dataset_source"]].rename(columns={"age_at_index": "age"}))

    if existing_rad_path.exists():
        df_rad_exist = pd.read_csv(existing_rad_path)
        if "grade" in df_rad_exist.columns:
            df_rad_exist["dataset_source"] = "BraTS_Extracted"
            grade_sources.append(df_rad_exist[["patient_id", "grade", "dataset_source"]].assign(age=np.nan))

    df_combined_grade = pd.concat(grade_sources, ignore_index=True)
    df_combined_grade = df_combined_grade.drop_duplicates(subset=["patient_id"], keep="first")
    df_combined_grade.to_csv(PROCESSED_DIR / "combined_grade_dataset.csv", index=False)

    logger.info(
        "=== STAGE 2 COMBINED GRADE DATASET ==="
        "\nTotal samples: %d | GBM: %d | LGG: %d",
        len(df_combined_grade),
        (df_combined_grade["grade"] == "GBM").sum(),
        (df_combined_grade["grade"] == "LGG").sum(),
    )

    # 6. Build Combined Survival Dataset (Stage 3)
    surv_sources = [
        df_upenn_clin[["patient_id", "grade", "survival_days", "event", "age", "dataset_source"]],
        df_brats_surv[["patient_id", "grade", "survival_days", "event", "age", "dataset_source"]],
        df_ivygap[["patient_id", "grade", "survival_days", "event", "age", "dataset_source"]],
    ]

    if existing_grade_path.exists():
        df_exist = pd.read_csv(existing_grade_path)
        df_exist_surv = df_exist.dropna(subset=["survival_days"]).copy()
        df_exist_surv["dataset_source"] = "TCGA"
        surv_sources.append(
            df_exist_surv[["patient_id", "grade", "survival_days", "event", "age_at_index", "dataset_source"]].rename(
                columns={"age_at_index": "age"}
            )
        )

    df_combined_surv = pd.concat(surv_sources, ignore_index=True)
    df_combined_surv = df_combined_surv.dropna(subset=["survival_days"]).drop_duplicates(subset=["patient_id"], keep="first")
    df_combined_surv.to_csv(PROCESSED_DIR / "combined_survival_dataset.csv", index=False)

    logger.info(
        "=== STAGE 3 COMBINED SURVIVAL DATASET ==="
        "\nTotal samples: %d | Events: %d | Censored: %d | Median Survival: %.0f days",
        len(df_combined_surv),
        (df_combined_surv["event"] == 1).sum(),
        (df_combined_surv["event"] == 0).sum(),
        df_combined_surv["survival_days"].median(),
    )


if __name__ == "__main__":
    build_and_save_all()
