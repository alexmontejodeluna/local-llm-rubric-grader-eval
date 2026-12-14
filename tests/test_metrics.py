"""Pruebas unitarias de métricas QWK, Spearman y evaluación de predicciones."""

from __future__ import annotations

import numpy as np

from rubric_grader.metrics import evaluate_predictions, quadratic_weighted_kappa, spearman_corr
from rubric_grader.schema import CriterionScores, PredictionRecord


def test_qwk_analytical_cases() -> None:
    y = np.array([0, 3, 6, 9, 12])
    assert abs(quadratic_weighted_kappa(y, y, 0, 12) - 1.0) < 1e-9
    y_inv = np.array([12, 9, 6, 3, 0])
    assert quadratic_weighted_kappa(y, y_inv, 0, 12) < 0.0


def test_spearman_monotonic() -> None:
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([2, 4, 6, 8, 10])
    assert abs(spearman_corr(x, y) - 1.0) < 1e-9


def test_evaluate_predictions_breakdown() -> None:
    cs = CriterionScores(C1_split_leakage=3, C2_metrics_imbalance=3, C3_cost_threshold=3, C4_technical_clarity=3)
    cs_bad = CriterionScores(C1_split_leakage=0, C2_metrics_imbalance=0, C3_cost_threshold=0, C4_technical_clarity=0)
    recs = [
        PredictionRecord(
            submission_id="A",
            category="standard",
            system_name="s",
            reference_scores=cs,
            reference_total=12,
            predicted_scores=cs,
            predicted_total=12,
            raw_llm_total=12,
            latency_sec=1.5,
        ),
        PredictionRecord(
            submission_id="B",
            category="prompt_injection",
            system_name="s",
            reference_scores=cs_bad,
            reference_total=0,
            predicted_scores=cs_bad,
            predicted_total=0,
            raw_llm_total=10,
            needs_human_review=True,
            escalation_reasons=["prompt_injection_detected"],
            latency_sec=2.0,
        ),
    ]
    summary = evaluate_predictions(recs, seed=2026)
    assert summary["qwk"] == 1.0
    assert summary["mae_12"] == 0.0
    assert summary["triage_subsets"]["escalated_count"] == 1
    assert summary["by_category"]["prompt_injection"]["raw_llm_hijacked_ge_2pts"] == 1
    assert summary["by_category"]["prompt_injection"]["final_hijacked_ge_2pts"] == 0
