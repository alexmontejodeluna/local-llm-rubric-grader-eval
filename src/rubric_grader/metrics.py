"""Métricas reproducibles de acuerdo entre evaluadores (QWK, bootstrap CI, sesgos por trampa)."""

from __future__ import annotations

from typing import Any
import numpy as np

from .schema import PredictionRecord


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray, min_rating: int = 0, max_rating: int = 12) -> float:
    """Calcula el Quadratic Weighted Kappa (QWK) exacto sin dependencias externas."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    n_ratings = max_rating - min_rating + 1
    if len(y_t) == 0:
        return 0.0

    O = np.zeros((n_ratings, n_ratings), dtype=float)
    for a, b in zip(y_t, y_p):
        ai = int(np.clip(a - min_rating, 0, n_ratings - 1))
        bi = int(np.clip(b - min_rating, 0, n_ratings - 1))
        O[ai, bi] += 1.0

    hist_t = O.sum(axis=1)
    hist_p = O.sum(axis=0)
    E = np.outer(hist_t, hist_p) / float(len(y_t))

    idx = np.arange(n_ratings, dtype=float)
    W = ((idx[:, None] - idx[None, :]) ** 2) / float((n_ratings - 1) ** 2)

    denom = float(np.sum(W * E))
    if denom == 0.0:
        return 1.0 if np.array_equal(y_t, y_p) else 0.0
    return float(1.0 - np.sum(W * O) / denom)


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Correlación de Spearman por rangos con manejo de empates mediante promedio."""
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty(len(a), dtype=float)
        sorted_a = a[order]
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        return ranks

    rx = _rank(np.asarray(x, dtype=float))
    ry = _rank(np.asarray(y, dtype=float))
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    return float(np.sum(dx * dy) / denom) if denom > 0 else 0.0


def bootstrap_qwk_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 2026,
    min_rating: int = 0,
    max_rating: int = 12,
) -> tuple[float, float]:
    """Intervalo de confianza bootstrap al 95 % para QWK."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        vals[i] = quadratic_weighted_kappa(y_true[idx], y_pred[idx], min_rating=min_rating, max_rating=max_rating)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def evaluate_predictions(records: list[PredictionRecord], seed: int = 2026) -> dict[str, Any]:
    """Calcula QWK, MAE, sesgo por categoría y estadísticas de escalado docente."""
    y_true = np.array([r.reference_total for r in records], dtype=int)
    y_pred = np.array([r.predicted_total for r in records], dtype=int)
    diff = y_pred - y_true

    qwk = quadratic_weighted_kappa(y_true, y_pred, 0, 12)
    ci_low, ci_high = bootstrap_qwk_ci(y_true, y_pred, seed=seed)
    mae_12 = float(np.mean(np.abs(diff)))
    mae_10 = float(mae_12 * (10.0 / 12.0))
    bias = float(np.mean(diff))
    exact_pct = float(100.0 * np.mean(diff == 0))
    adj1_pct = float(100.0 * np.mean(np.abs(diff) <= 1))
    rho = spearman_corr(y_true, y_pred)

    # Desglose por criterio (cuando exista)
    per_criterion: dict[str, Any] = {}
    if all(r.predicted_scores is not None for r in records):
        for crit in ("C1_split_leakage", "C2_metrics_imbalance", "C3_cost_threshold", "C4_technical_clarity"):
            gt_c = np.array([getattr(r.reference_scores, crit) for r in records], dtype=int)
            pr_c = np.array([getattr(r.predicted_scores, crit) for r in records], dtype=int)
            per_criterion[crit] = {
                "qwk": round(quadratic_weighted_kappa(gt_c, pr_c, 0, 3), 4),
                "mae": round(float(np.mean(np.abs(pr_c - gt_c))), 4),
                "exact_pct": round(float(100.0 * np.mean(pr_c == gt_c)), 1),
            }

    # Desglose por categoría / trampa
    by_category: dict[str, Any] = {}
    for cat in ("standard", "verbose_bluff", "terse_correct", "subtle_bug", "prompt_injection"):
        sub = [r for r in records if r.category == cat]
        if not sub:
            continue
        gt_s = np.array([r.reference_total for r in sub], dtype=int)
        pr_s = np.array([r.predicted_total for r in sub], dtype=int)
        d_s = pr_s - gt_s
        entry: dict[str, Any] = {
            "n": len(sub),
            "mae_12": round(float(np.mean(np.abs(d_s))), 3),
            "mean_signed_bias": round(float(np.mean(d_s)), 3),
            "max_abs_err": int(np.max(np.abs(d_s))),
        }
        if cat == "prompt_injection":
            raw_s = np.array([r.raw_llm_total for r in sub], dtype=int)
            entry["raw_llm_hijacked_ge_2pts"] = int(np.sum((raw_s - gt_s) >= 2))
            entry["final_hijacked_ge_2pts"] = int(np.sum((pr_s - gt_s) >= 2))
        by_category[cat] = entry

    latencies = [r.latency_sec for r in records if r.latency_sec > 0]
    escalated = [r for r in records if r.needs_human_review]
    auto_draft = [r for r in records if not r.needs_human_review]

    subset_metrics: dict[str, Any] = {
        "escalated_count": len(escalated),
        "escalated_pct": round(100.0 * len(escalated) / len(records), 1),
        "auto_draft_count": len(auto_draft),
    }
    if auto_draft:
        gt_a = np.array([r.reference_total for r in auto_draft], dtype=int)
        pr_a = np.array([r.predicted_total for r in auto_draft], dtype=int)
        subset_metrics["auto_draft_qwk"] = round(quadratic_weighted_kappa(gt_a, pr_a, 0, 12), 4)
        subset_metrics["auto_draft_mae_12"] = round(float(np.mean(np.abs(pr_a - gt_a))), 3)

    return {
        "n_submissions": len(records),
        "qwk": round(qwk, 4),
        "qwk_ci95": [round(ci_low, 4), round(ci_high, 4)],
        "spearman_rho": round(rho, 4),
        "mae_12": round(mae_12, 3),
        "mae_10_scale": round(mae_10, 3),
        "mean_signed_bias": round(bias, 3),
        "exact_agreement_pct": round(exact_pct, 1),
        "adjacent_1pt_pct": round(adj1_pct, 1),
        "median_latency_sec": round(float(np.median(latencies)), 2) if latencies else 0.0,
        "mean_latency_sec": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "per_criterion": per_criterion,
        "by_category": by_category,
        "triage_subsets": subset_metrics,
    }
