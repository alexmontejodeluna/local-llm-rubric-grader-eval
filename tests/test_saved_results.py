"""Verifica la integridad del corpus y que los resultados guardados coincidan con el cálculo en Python."""

from __future__ import annotations

import json
from pathlib import Path

from rubric_grader.cli import load_predictions
from rubric_grader.metrics import evaluate_predictions

ROOT = Path(__file__).resolve().parents[1]


def test_saved_predictions_and_summary_when_present() -> None:
    summary_path = ROOT / "results" / "summary_metrics.json"
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["n_submissions"] == 40
    for sys_name, fname in [
        ("holistic_qwen3b", "predictions_holistic_qwen3b.jsonl"),
        ("rubric_qwen1_5b", "predictions_rubric_qwen1_5b.jsonl"),
        ("rubric_qwen3b", "predictions_rubric_qwen3b.jsonl"),
        ("hybrid_checks_plus_qwen3b", "predictions_hybrid_qwen3b.jsonl"),
        ("hybrid_posthoc_ast_qwen3b", "predictions_hybrid_posthoc_qwen3b.jsonl"),
    ]:
        recs = load_predictions(ROOT / "results" / fname)
        assert len(recs) == 40
        recomputed = evaluate_predictions(recs, seed=2026)
        assert recomputed == summary["systems"][sys_name]
