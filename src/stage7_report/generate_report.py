"""
Stage 6 — Report Generation (3-Stage NeuroScan Pipeline)
=========================================================
Renders a structured Markdown report from Stage 1, 2, and 3 outputs.
No external API calls. Fully template + rule-based.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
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
    config_path: str = "config/config.yaml",
    output_dir: str = "reports",
) -> Path:
    """
    Render and save the 3-stage Markdown clinical report.

    Parameters
    ----------
    patient_id      : str
    grade           : 'LGG' or 'GBM'
    gbm_probability : float  P(GBM)
    risk_score      : float  cumulative hazard risk
    survival_prob   : float  P(survival > 1 year)
    uncertainty     : float  mean predictive entropy (default 0.0)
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

    context = {
        "institution": cfg["report"].get("institution", "NeuroScan Clinical AI System"),
        "disclaimer": cfg["report"].get(
            "disclaimer",
            "This report is AI-generated for academic decision support and must be reviewed by a qualified neurosurgeon.",
        ),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "patient_id": patient_id,
        "grade": grade,
        "gbm_probability": gbm_probability,
        "risk_score": risk_score,
        "survival_prob_1yr": survival_prob,
        "uncertainty": uncertainty,
    }

    rendered = template.render(**context)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"report_{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_path.write_text(rendered, encoding="utf-8")

    logger.info("Report written → %s", report_path)
    return report_path
