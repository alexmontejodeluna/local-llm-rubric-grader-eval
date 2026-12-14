"""CLI para ejecutar evaluaciones locales con llama.cpp o verificar resultados guardados."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .charts import render_grader_chart
from .metrics import evaluate_predictions
from .pipeline import apply_hybrid_guardrails, grade_analytic_llm, grade_holistic, grade_hybrid_llm
from .schema import PredictionRecord, SyntheticSubmission
from .static_checks import inspect_submission_static


def load_submissions(path: str | Path) -> list[SyntheticSubmission]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [SyntheticSubmission.model_validate_json(line) for line in lines if line.strip()]


def save_predictions(records: list[PredictionRecord], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "\n".join(r.model_dump_json() for r in records) + "\n",
        encoding="utf-8",
    )


def load_predictions(path: str | Path) -> list[PredictionRecord]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [PredictionRecord.model_validate_json(line) for line in lines if line.strip()]


def build_posthoc_predictions(
    data_path: str | Path,
    rubric_preds_path: str | Path,
    out_path: str | Path,
) -> list[PredictionRecord]:
    subs = {s.submission_id: s for s in load_submissions(data_path)}
    rubric_recs = load_predictions(rubric_preds_path)
    posthoc_recs: list[PredictionRecord] = []
    for rec in rubric_recs:
        if rec.predicted_scores is None:
            raise ValueError(f"Missing predicted_scores in {rec.submission_id}")
        sub = subs[rec.submission_id]
        rep = inspect_submission_static(sub.spanish_explanation, sub.python_code)
        posthoc_recs.append(
            apply_hybrid_guardrails(
                sub=sub,
                raw_llm_scores=rec.predicted_scores,
                feedback_es=rec.feedback_es,
                latency_sec=rec.latency_sec,
                static_report=rep,
                system_name="hybrid_posthoc_ast_qwen3b",
            )
        )
    save_predictions(posthoc_recs, out_path)
    return posthoc_recs


def rebuild_summary_and_chart(results_dir: str | Path, chart_path: str | Path) -> dict:
    rdir = Path(results_dir)
    systems = [
        ("holistic_qwen3b", "predictions_holistic_qwen3b.jsonl"),
        ("rubric_qwen1_5b", "predictions_rubric_qwen1_5b.jsonl"),
        ("rubric_qwen3b", "predictions_rubric_qwen3b.jsonl"),
        ("hybrid_checks_plus_qwen3b", "predictions_hybrid_qwen3b.jsonl"),
        ("hybrid_posthoc_ast_qwen3b", "predictions_hybrid_posthoc_qwen3b.jsonl"),
    ]
    summary_systems = {}
    hybrid_records: list[PredictionRecord] = []
    for sys_name, fname in systems:
        recs = load_predictions(rdir / fname)
        summary_systems[sys_name] = evaluate_predictions(recs, seed=2026)
        if sys_name == "hybrid_posthoc_ast_qwen3b":
            hybrid_records = recs

    summary = {
        "dataset": "data/synthetic_submissions.jsonl (100% synthetic FP ML submissions)",
        "n_submissions": len(hybrid_records),
        "systems": summary_systems,
    }
    (rdir / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    render_grader_chart(summary, hybrid_records, chart_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rubric-eval")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run-system", help="Ejecuta un sistema concreto contra llama-server local.")
    p_run.add_argument(
        "--system",
        required=True,
        choices=["holistic_qwen3b", "rubric_qwen1_5b", "rubric_qwen3b", "hybrid_checks_plus_qwen3b"],
    )
    p_run.add_argument("--base-url", default="http://127.0.0.1:8091")
    p_run.add_argument("--data", default="data/synthetic_submissions.jsonl")
    p_run.add_argument("--out", required=True)

    p_post = sub.add_parser("build-posthoc", help="Aplica guardrails post-hoc AST sobre predictions_rubric_qwen3b.jsonl.")
    p_post.add_argument("--data", default="data/synthetic_submissions.jsonl")
    p_post.add_argument("--rubric-preds", default="results/predictions_rubric_qwen3b.jsonl")
    p_post.add_argument("--out", default="results/predictions_hybrid_posthoc_qwen3b.jsonl")

    p_build = sub.add_parser("build-summary", help="Reconstruye summary_metrics.json y el gráfico desde results/.")
    p_build.add_argument("--results-dir", default="results")
    p_build.add_argument("--chart", default="assets/rubric_grader_overview.png")

    p_ver = sub.add_parser("verify-saved", help="Verifica que results/summary_metrics.json coincide con los JSONL.")
    p_ver.add_argument("--results-dir", default="results")

    args = parser.parse_args(argv)

    if args.command == "run-system":
        from .llm_client import LocalOpenAIClient

        subs = load_submissions(args.data)
        client = LocalOpenAIClient(base_url=args.base_url)
        records: list[PredictionRecord] = []
        for idx, s in enumerate(subs, start=1):
            if args.system == "holistic_qwen3b":
                rec = grade_holistic(s, client, args.system)
            elif args.system in ("rubric_qwen1_5b", "rubric_qwen3b"):
                rec = grade_analytic_llm(s, client, args.system)
            else:
                rec = grade_hybrid_llm(s, client, args.system)
            records.append(rec)
            print(
                f"[{args.system}] {idx}/{len(subs)} {s.submission_id} ({s.category}) -> "
                f"pred={rec.predicted_total} vs ref={rec.reference_total} ({rec.latency_sec}s)",
                flush=True,
            )
        save_predictions(records, args.out)
        return 0

    if args.command == "build-posthoc":
        recs = build_posthoc_predictions(args.data, args.rubric_preds, args.out)
        print(f"Saved {len(recs)} post-hoc predictions -> {args.out}")
        return 0

    if args.command == "build-summary":
        summary = rebuild_summary_and_chart(args.results_dir, args.chart)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "verify-saved":
        rdir = Path(args.results_dir)
        saved = json.loads((rdir / "summary_metrics.json").read_text(encoding="utf-8"))
        systems = [
            ("holistic_qwen3b", "predictions_holistic_qwen3b.jsonl"),
            ("rubric_qwen1_5b", "predictions_rubric_qwen1_5b.jsonl"),
            ("rubric_qwen3b", "predictions_rubric_qwen3b.jsonl"),
            ("hybrid_checks_plus_qwen3b", "predictions_hybrid_qwen3b.jsonl"),
            ("hybrid_posthoc_ast_qwen3b", "predictions_hybrid_posthoc_qwen3b.jsonl"),
        ]
        for sys_name, fname in systems:
            recs = load_predictions(rdir / fname)
            recomputed = evaluate_predictions(recs, seed=2026)
            if recomputed != saved["systems"][sys_name]:
                print(f"Mismatch in {sys_name}!", file=sys.stderr)
                return 1
        print("OK: summary_metrics.json matches all saved prediction JSONL files.")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
