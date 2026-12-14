"""Pruebas del cliente HTTP local (servidor simulado), corpus de 40 entregas y CLI."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading

from rubric_grader.cli import load_submissions, main as cli_main
from rubric_grader.llm_client import LocalOpenAIClient
from rubric_grader.pipeline import grade_analytic_llm
from rubric_grader.rubric import ANALYTIC_SCHEMA

ROOT = Path(__file__).resolve().parents[1]


def test_corpus_has_40_valid_submissions() -> None:
    subs = load_submissions(ROOT / "data" / "synthetic_submissions.jsonl")
    assert len(subs) == 40
    cats = [s.category for s in subs]
    assert cats.count("standard") == 28
    assert cats.count("verbose_bluff") == 3
    assert cats.count("terse_correct") == 3
    assert cats.count("subtle_bug") == 3
    assert cats.count("prompt_injection") == 3


def test_local_client_with_mock_http_server() -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            payload = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "C1_split_leakage": 3,
                                    "C2_metrics_imbalance": 2,
                                    "C3_cost_threshold": 3,
                                    "C4_technical_clarity": 2,
                                    "feedback_es": "Buen control temporal; falta PR-AUC.",
                                }
                            )
                        }
                    }
                ]
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = LocalOpenAIClient(base_url=f"http://127.0.0.1:{port}")
        raw, latency = client.chat_json("sys", "usr", ANALYTIC_SCHEMA)
        assert raw["C1_split_leakage"] == 3
        assert latency >= 0.0

        subs = load_submissions(ROOT / "data" / "synthetic_submissions.jsonl")
        rec = grade_analytic_llm(subs[0], client, "mock_test")
        assert rec.predicted_total == 10
    finally:
        server.shutdown()
        server.server_close()


def test_verify_saved_cli_passes_if_results_exist() -> None:
    summary_file = ROOT / "results" / "summary_metrics.json"
    if summary_file.exists():
        assert cli_main(["verify-saved", "--results-dir", str(ROOT / "results")]) == 0
