"""
Tests — Stage 5 Priority Rules
================================
Unit tests covering all three priority tiers (Urgent / Moderate / Routine)
with known, deterministic input combinations.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.stage5_priority_score.priority_rules import compute_priority_score, PriorityResult

CONFIG = "config/Config.yaml"


class TestUrgentTier:
    """GBM + critical location + high risk → score should be ≥ 80 (Urgent)."""

    def test_gbm_brainstem_high_risk(self):
        result = compute_priority_score(
            grade="GBM",
            risk_score=5.0,          # max normalised risk
            location="Brainstem",    # critical region
            uncertainty=0.9,         # high uncertainty
            config_path=CONFIG,
        )
        assert isinstance(result, PriorityResult)
        assert result.tier == "Urgent", f"Expected Urgent, got {result.tier} (score={result.score})"
        assert result.score >= 80

    def test_gbm_motor_cortex(self):
        result = compute_priority_score(
            grade="GBM",
            risk_score=4.0,
            location="Motor Cortex",
            uncertainty=0.5,
            config_path=CONFIG,
        )
        assert result.tier == "Urgent"

    def test_reasons_populated(self):
        result = compute_priority_score(
            grade="GBM",
            risk_score=5.0,
            location="Thalamus",
            uncertainty=0.8,
            config_path=CONFIG,
        )
        assert len(result.reasons) >= 2
        assert any("GBM" in r or "critical" in r.lower() for r in result.reasons)


class TestModerateTier:
    """GBM + non-critical location + moderate risk → 50 ≤ score < 80."""

    def test_gbm_non_critical(self):
        result = compute_priority_score(
            grade="GBM",
            risk_score=1.5,
            location="Frontal Pole",      # not in critical list
            uncertainty=0.05,
            config_path=CONFIG,
        )
        assert result.tier in ("Moderate", "Urgent"), (
            f"Expected Moderate or Urgent for GBM, got {result.tier} (score={result.score})"
        )

    def test_lgg_critical_location(self):
        result = compute_priority_score(
            grade="LGG",
            risk_score=3.5,
            location="Hippocampus",       # critical region
            uncertainty=0.2,
            config_path=CONFIG,
        )
        assert result.tier in ("Moderate", "Urgent")
        assert result.score >= 50


class TestClinicalFloor:
    """GBM must never be classified as Routine (clinical floor rule)."""

    def test_gbm_never_routine_worst_case(self):
        """Absolute minimum inputs for GBM → still at least Moderate."""
        result = compute_priority_score(
            grade="GBM",
            risk_score=0.0,     # zero risk
            location="Unknown", # no atlas match, non-critical
            uncertainty=0.0,    # zero uncertainty
            config_path=CONFIG,
        )
        assert result.tier != "Routine", (
            f"Clinical floor broken: GBM scored Routine (score={result.score})"
        )
        assert result.tier in ("Moderate", "Urgent")
        assert any("floor" in r.lower() or "GBM" in r for r in result.reasons)

    def test_floor_reason_in_output(self):
        """Floor activation should add a human-readable reason."""
        result = compute_priority_score(
            grade="GBM",
            risk_score=0.1,
            location="Frontal Pole",
            uncertainty=0.01,
            config_path=CONFIG,
        )
        # At least one reason must mention GBM or the floor
        assert any("GBM" in r or "floor" in r.lower() for r in result.reasons)


class TestRoutineTier:
    """LGG + non-critical location + low risk → score < 50 (Routine)."""


    def test_lgg_frontal_low_risk(self):
        result = compute_priority_score(
            grade="LGG",
            risk_score=0.2,
            location="Frontal Pole",
            uncertainty=0.02,
            config_path=CONFIG,
        )
        assert result.tier == "Routine", (
            f"Expected Routine, got {result.tier} (score={result.score})"
        )
        assert result.score < 50

    def test_score_is_bounded(self):
        result = compute_priority_score(
            grade="LGG",
            risk_score=0.0,
            location="Unknown",
            uncertainty=0.0,
            config_path=CONFIG,
        )
        assert 0 <= result.score <= 100


class TestScoreProperties:
    """Property-based sanity checks."""

    def test_gbm_always_higher_than_lgg_same_inputs(self):
        base_kwargs = dict(
            risk_score=2.0,
            location="Frontal Pole",
            uncertainty=0.1,
            config_path=CONFIG,
        )
        gbm_result = compute_priority_score(grade="GBM", **base_kwargs)
        lgg_result = compute_priority_score(grade="LGG", **base_kwargs)
        assert gbm_result.score > lgg_result.score

    def test_critical_location_increases_score(self):
        base_kwargs = dict(
            grade="LGG",
            risk_score=1.0,
            uncertainty=0.1,
            config_path=CONFIG,
        )
        critical = compute_priority_score(location="Brainstem", **base_kwargs)
        non_critical = compute_priority_score(location="Frontal Pole", **base_kwargs)
        assert critical.score > non_critical.score


class TestUncertaintyReviewFlag:
    """Uncertainty flags the case for manual review; it never changes urgency."""

    def test_uncertainty_does_not_change_score(self):
        kw = dict(grade="LGG", risk_score=1.0, location="Frontal Pole", config_path=CONFIG)
        low = compute_priority_score(uncertainty=0.0, **kw)
        high = compute_priority_score(uncertainty=0.9, **kw)
        assert low.score == high.score
        assert not low.needs_review and high.needs_review

    def test_tumour_uncertainty_ignores_background(self):
        import numpy as np
        from src.stage1_segmentation.uncertainty import tumour_uncertainty
        ent = np.zeros((4, 4, 4)); ent[0, 0, 0] = 0.6
        mask = np.zeros((4, 4, 4), dtype=np.uint8); mask[0, 0, 0] = 2
        assert tumour_uncertainty(ent, mask) == 0.6
