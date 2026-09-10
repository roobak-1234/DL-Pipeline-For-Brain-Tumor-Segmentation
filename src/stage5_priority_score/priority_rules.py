"""
Stage 5 — Rule-Based Surgery Priority Scoring
===============================================
Pure Python logic. No ML. No external API.

Computes a 0-100 priority score from four inputs:
  1. Tumor grade (LGG / GBM)
  2. Risk score (float, higher = worse)
  3. Tumor location (brain region name)
  4. Uncertainty (mean predictive entropy from Stage 1)

Then maps score → priority tier: Urgent / Moderate / Routine.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import yaml

logger = logging.getLogger(__name__)


@dataclass
class PriorityResult:
    score: float
    tier: str                          # 'Urgent' | 'Moderate' | 'Routine'
    reasons: List[str] = field(default_factory=list)
    grade: str = ""
    location: str = ""
    risk_score: float = 0.0
    uncertainty: float = 0.0


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def compute_priority_score(
    grade: str,
    risk_score: float,
    location: str,
    uncertainty: float,
    config_path: str = "config/config.yaml",
) -> PriorityResult:
    """
    Compute a rule-based priority score.

    Parameters
    ----------
    grade       : 'LGG' or 'GBM'
    risk_score  : float — from Stage 4 (higher = worse prognosis)
    location    : str   — brain region from Stage 5 atlas lookup
    uncertainty : float — mean predictive entropy from Stage 1 MC Dropout

    Returns
    -------
    PriorityResult with score, tier, and human-readable reasons.
    """
    cfg = _load_config(config_path)
    ps_cfg = cfg["priority_score"]
    weights = ps_cfg["weights"]
    critical_regions = ps_cfg["critical_regions"]
    thresholds = ps_cfg["thresholds"]

    reasons: list[str] = []
    score = 0.0

    # ── Grade component (0–30) ────────────────────────────────
    if grade.upper() == "GBM":
        grade_score = weights["grade"]         # full 30 pts
        reasons.append("Grade IV (GBM) — highest malignancy class")
    else:
        grade_score = weights["grade"] * 0.3   # LGG = 9 pts
        reasons.append("Grade II/III (LGG) — lower malignancy class")
    score += grade_score

    # ── Risk component (0–30) — risk_score normalised to [0,1] ─
    # Supports both 0–100 standardized risk score and legacy 0–5 scale
    if risk_score > 5.0:
        risk_normalised = min(max(risk_score / 100.0, 0.0), 1.0)
    else:
        risk_normalised = min(max(risk_score / 5.0, 0.0), 1.0)
    risk_component = weights["risk"] * risk_normalised
    score += risk_component
    if risk_score > 5.0:
        reasons.append(f"Survival risk score: {risk_score:.1f}/100 → component {risk_component:.1f}/30")
    else:
        reasons.append(f"Survival risk score: {risk_score:.2f} → component {risk_component:.1f}/30")

    # ── Location component (0–25) ─────────────────────────────
    if location in critical_regions:
        location_score = weights["location"]
        reasons.append(f"Tumor in critical region: '{location}'")
    else:
        location_score = weights["location"] * 0.4
        reasons.append(f"Tumor region: '{location}' (non-critical)")
    score += location_score

    # ── Uncertainty component (0–15) ──────────────────────────
    # Clamp entropy to [0, 1]; high uncertainty → higher urgency
    uncertainty_normalised = min(uncertainty / 1.0, 1.0)
    uncertainty_score = weights["uncertainty"] * uncertainty_normalised
    score += uncertainty_score
    if uncertainty > cfg["segmentation"]["uncertainty_threshold"]:
        reasons.append(
            f"High segmentation uncertainty (entropy={uncertainty:.3f}) — "
            "manual review recommended"
        )

    score = round(score, 2)

    # ── Clinical floor rule ───────────────────────────────────
    # GBM (Grade IV) is the most aggressive primary brain tumor.
    # It is clinically inappropriate to classify any GBM as "Routine".
    # Floor the score to the Moderate threshold if grade is GBM.
    moderate_threshold = thresholds["moderate"]
    if grade.upper() == "GBM" and score < moderate_threshold:
        reasons.append(
            f"Clinical floor applied: GBM cannot be Routine "
            f"(raw score {score} → floored to {moderate_threshold})"
        )
        score = float(moderate_threshold)

    # ── Tier classification ───────────────────────────────────
    if score >= thresholds["urgent"]:
        tier = "Urgent"
    elif score >= thresholds["moderate"]:
        tier = "Moderate"
    else:
        tier = "Routine"

    logger.info("Priority score=%.2f  tier='%s'", score, tier)

    return PriorityResult(
        score=score,
        tier=tier,
        reasons=reasons,
        grade=grade,
        location=location,
        risk_score=risk_score,
        uncertainty=uncertainty,
    )
