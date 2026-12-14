"""
Stage 7 — Report Generation (5-Stage NeuroScan Pipeline)
=========================================================
Renders a structured Markdown report from all 5 stage outputs.
No external API calls. Fully template + rule-based.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/Config.yaml") -> dict:
    if not Path(config_path).exists():
        config_path = "config/Config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def generate_report(
    patient_id: str,
    grade: str,
    gbm_probability: float,
    risk_score: float,
    survival_prob: float,
    uncertainty: float = 0.0,
    priority_result: Optional[object] = None,
    shap_grade: Optional[dict] = None,
    shap_risk: Optional[dict] = None,
    seg_meta: Optional[Dict] = None,
    gradcam_path: Optional[str] = None,
    patient_age: float = 55.0,
    config_path: str = "config/Config.yaml",
    output_dir: str = "reports",
) -> Path:
    """
    Render and save the 5-stage Markdown clinical report.

    Parameters
    ----------
    patient_id      : str
    grade           : 'LGG' or 'GBM'
    gbm_probability : float  P(GBM)
    risk_score      : float  cumulative hazard risk (0–100 scale)
    survival_prob   : float  P(survival > 1 year)
    uncertainty     : float  mean predictive entropy (default 0.0)
    priority_result : PriorityResult  from stage5_priority_score.priority_rules
    shap_grade      : dict   top SHAP feature contributions for grade model
    shap_risk       : dict   top SHAP feature contributions for risk model
    seg_meta        : dict   segmentation metadata (class_voxel_counts etc.)
    gradcam_path    : str    path to saved Grad-CAM PNG (or None)
    patient_age     : float  patient age in years
    output_dir      : str    where to save the rendered report

    Returns
    -------
    report_path : Path to the written .md file
    """
    cfg = _load_config(config_path)
    template_path = Path(cfg["report"]["template"])

    env = Environment(
        loader=FileSystemLoader(str(template_path.parent)),
        autoescape=select_autoescape([]),
    )
    template = env.get_template(template_path.name)

    # Extract priority_result fields safely — priority_result may be None if stage 4 fails
    if priority_result is not None:
        priority_score = float(getattr(priority_result, "score", 0.0))
        priority_tier = str(getattr(priority_result, "tier", "N/A"))
        priority_location = str(getattr(priority_result, "location", "Unknown"))
        priority_reasons = list(getattr(priority_result, "reasons", []))
    else:
        priority_score = 0.0
        priority_tier = "N/A"
        priority_location = "Unknown"
        priority_reasons = []

    # Build voxel count summary from seg_meta
    # BraTS labels: 0=Background, 1=NCR/NET, 2=Edema, 4=Enhancing Tumor
    voxel_counts = {}
    if seg_meta and "class_voxel_counts" in seg_meta:
        label_names = {0: "Background", 1: "Necrotic Core (NCR/NET)", 2: "Peritumoral Edema (ED)", 4: "Enhancing Tumor (ET)"}
        for label_id, count in seg_meta["class_voxel_counts"].items():
            name = label_names.get(int(label_id), f"Label {label_id}")
            voxel_counts[name] = int(count)

    context = {
        "institution": cfg["report"].get("institution", "NeuroScan Clinical AI System"),
        "disclaimer": cfg["report"].get(
            "disclaimer",
            "This report is AI-generated for academic decision support and must be reviewed by a qualified neurosurgeon.",
        ),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "patient_id": patient_id,
        "patient_age": patient_age,
        "grade": grade,
        "gbm_probability": gbm_probability,
        "risk_score": risk_score,
        "survival_prob_1yr": survival_prob,
        "uncertainty": uncertainty,
        # Stage 4 — Surgical Priority Score
        "priority_score": priority_score,
        "priority_tier": priority_tier,
        "priority_location": priority_location,
        "priority_reasons": priority_reasons,
        # Stage 5 — SHAP Explainability
        "shap_grade": shap_grade or {},
        "shap_risk": shap_risk or {},
        # Stage 1 — Voxel counts
        "voxel_counts": voxel_counts,
        # Stage 5 — Grad-CAM
        "gradcam_path": gradcam_path or "",
    }

    rendered = template.render(**context)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"report_{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_path.write_text(rendered, encoding="utf-8")

    logger.info("Report written → %s", report_path)
    return report_path
