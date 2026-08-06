"""
Stage 7 — Report Generation
=============================
Renders a Jinja2 Markdown report from pipeline outputs.
No external API calls. Fully template + rule-based.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def generate_report(
    patient_id: str,
    grade: str,
    gbm_probability: float,
    risk_score: float,
    survival_prob: float,
    priority_result,          # PriorityResult dataclass from stage5
    shap_grade: dict,
    shap_risk: dict,
    uncertainty: float,
    config_path: str = "config/config.yaml",
    output_dir: str = "reports",
) -> Path:
    """
    Render and save the Markdown clinical report.

    Parameters
    ----------
    patient_id      : str
    grade           : 'LGG' or 'GBM'
    gbm_probability : float  P(GBM)
    risk_score      : float  cumulative hazard risk
    survival_prob   : float  P(survival > 1 year)
    priority_result : PriorityResult
    shap_grade      : dict {feature: shap_value}
    shap_risk       : dict {feature: shap_value}
    uncertainty     : float mean predictive entropy
    output_dir      : str  where to save the rendered report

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
        "institution": cfg["report"]["institution"],
        "disclaimer": cfg["report"]["disclaimer"],
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "patient_id": patient_id,
        "grade": grade,
        "gbm_probability": gbm_probability,
        "risk_score": risk_score,
        "survival_prob_1yr": survival_prob,
        "priority_score": priority_result.score if priority_result else None,
        "priority_tier": priority_result.tier if priority_result else None,
        "priority_reasons": priority_result.reasons if priority_result else [],
        "tumor_location": priority_result.location if priority_result else None,
        "uncertainty": uncertainty,
        "shap_grade": shap_grade,
        "shap_risk": shap_risk,
    }

    rendered = template.render(**context)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"report_{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_path.write_text(rendered, encoding="utf-8")

    logger.info("Report written → %s", report_path)
    return report_path
