"""Generador del panel visual para la evaluación de corrección asistida con LLM locales."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .schema import PredictionRecord

SYSTEM_LABELS = {
    "holistic_qwen3b": "Holístico\nQwen-3B",
    "rubric_qwen1_5b": "Rúbrica\n1.5B",
    "rubric_qwen3b": "Rúbrica\nQwen-3B",
    "hybrid_checks_plus_qwen3b": "Híbrido\nprompt AST",
    "hybrid_posthoc_ast_qwen3b": "Híbrido\npost-hoc AST",
}


def render_grader_chart(
    summary: dict[str, Any],
    hybrid_records: list[PredictionRecord],
    output_path: str | Path,
) -> Path:
    """Genera un gráfico de 3 paneles sobre fondo blanco legible en móvil."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.5), dpi=200, facecolor="#ffffff")
    fig.subplots_adjust(top=0.77, bottom=0.19, left=0.055, right=0.975, wspace=0.30)

    fig.suptitle(
        "Corrección asistida de prácticas FP con LLM locales (Qwen2.5 + llama.cpp)",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "40 entregas sintéticas (28 estándar + 12 trampas: verborrea, telegráficas, bug sutil, prompt injection) · Rúbrica 0-12",
        ha="center",
        fontsize=10.0,
        color="#475569",
    )

    systems_order = [
        "holistic_qwen3b",
        "rubric_qwen1_5b",
        "rubric_qwen3b",
        "hybrid_checks_plus_qwen3b",
        "hybrid_posthoc_ast_qwen3b",
    ]
    systems_data = summary["systems"]

    # --- Panel A: QWK con IC 95% ---
    ax = axes[0]
    ax.set_facecolor("#ffffff")
    qwks = [systems_data[s]["qwk"] for s in systems_order]
    ci_lows = [max(0.0, systems_data[s]["qwk"] - systems_data[s]["qwk_ci95"][0]) for s in systems_order]
    ci_highs = [max(0.0, systems_data[s]["qwk_ci95"][1] - systems_data[s]["qwk"]) for s in systems_order]
    labels_a = [SYSTEM_LABELS[s] for s in systems_order]
    colors_a = ["#94a3b8", "#f59e0b", "#0284c7", "#6366f1", "#059669"]

    x = np.arange(len(systems_order))
    bars = ax.bar(x, qwks, color=colors_a, width=0.55, edgecolor="#1e293b", linewidth=0.6)
    ax.errorbar(x, qwks, yerr=[ci_lows, ci_highs], fmt="none", ecolor="#0f172a", elinewidth=1.4, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=7.6)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Acuerdo QWK con referencia humana", fontsize=9.6, color="#1e293b")
    ax.set_title("A. Acuerdo global (QWK + IC 95 %)", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    for bar, v, hi in zip(bars, qwks, ci_highs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(1.06, v + hi + 0.03),
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0f172a",
        )

    # --- Panel B: Sesgo firmado por categoría trampa ---
    ax = axes[1]
    ax.set_facecolor("#ffffff")
    trap_cats = ["verbose_bluff", "terse_correct", "subtle_bug", "prompt_injection"]
    trap_labels = ["Verborrea\n(bluff)", "Correcta\ntelegráfica", "Bug sutil\n(código)", "Prompt\ninjection"]
    bias_r3b = [systems_data["rubric_qwen3b"]["by_category"][c]["mean_signed_bias"] for c in trap_cats]
    bias_hyb = [systems_data["hybrid_posthoc_ast_qwen3b"]["by_category"][c]["mean_signed_bias"] for c in trap_cats]

    xt = np.arange(len(trap_cats))
    w = 0.34
    b1 = ax.bar(xt - w / 2, bias_r3b, width=w, color="#0284c7", label="Solo Qwen-3B", edgecolor="#1e293b", linewidth=0.6)
    b2 = ax.bar(xt + w / 2, bias_hyb, width=w, color="#059669", label="Híbrido post-hoc AST", edgecolor="#1e293b", linewidth=0.6)
    ax.axhline(0.0, color="#334155", linewidth=1.0)
    ax.set_xticks(xt)
    ax.set_xticklabels(trap_labels, fontsize=8.4)
    all_b = bias_r3b + bias_hyb
    lo = min(-2.5, min(all_b) - 1.3)
    hi = max(4.2, max(all_b) + 2.2)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("Sesgo medio firmado (pred − ref, pts /12)", fontsize=9.3, color="#1e293b")
    ax.set_title("B. Dónde fallan ante trampas", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            offset = 0.25 if v >= 0 else -0.35
            va = "bottom" if v >= 0 else "top"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + offset,
                f"{v:+.1f}",
                ha="center",
                va=va,
                fontsize=8.0,
                fontweight="bold",
                color="#0f172a",
            )

    # --- Panel C: Dispersión Referencia vs Híbrido con escalado docente ---
    ax = axes[2]
    ax.set_facecolor("#ffffff")
    auto_pts = [(r.reference_total, r.predicted_total) for r in hybrid_records if not r.needs_human_review]
    esc_pts = [(r.reference_total, r.predicted_total) for r in hybrid_records if r.needs_human_review]

    ax.plot([0, 12], [0, 12], linestyle="--", color="#64748b", linewidth=1.1, label="Acuerdo ideal")
    rng = np.random.default_rng(7)
    if auto_pts:
        ax_x = np.array([p[0] for p in auto_pts], dtype=float) + rng.uniform(-0.18, 0.18, len(auto_pts))
        ax_y = np.array([p[1] for p in auto_pts], dtype=float) + rng.uniform(-0.18, 0.18, len(auto_pts))
        ax.scatter(ax_x, ax_y, color="#059669", s=54, alpha=0.85, edgecolors="#0f172a", linewidths=0.5, label=f"Borrador auto ({len(auto_pts)})")
    if esc_pts:
        ex_x = np.array([p[0] for p in esc_pts], dtype=float) + rng.uniform(-0.18, 0.18, len(esc_pts))
        ex_y = np.array([p[1] for p in esc_pts], dtype=float) + rng.uniform(-0.18, 0.18, len(esc_pts))
        ax.scatter(ex_x, ex_y, color="#dc2626", marker="D", s=64, alpha=0.90, edgecolors="#0f172a", linewidths=0.6, label=f"Revisión docente ({len(esc_pts)})")

    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(-0.5, 12.5)
    ax.set_xticks(range(0, 13, 3))
    ax.set_yticks(range(0, 13, 3))
    ax.set_xlabel("Nota de referencia (0-12)", fontsize=9.6, color="#1e293b")
    ax.set_ylabel("Nota sistema híbrido (0-12)", fontsize=9.6, color="#1e293b")
    ax.set_title("C. Triaje docente (post-hoc AST + 3B)", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(True, linestyle="--", alpha=0.32, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.3, loc="upper left")

    fig.text(
        0.5,
        0.025,
        "Datos 100 % sintéticos (n=40 entregas) · Inferencia CPU local con llama.cpp · EU AI Act Anexo III: uso asistivo con supervisión humana · Alejandro Montejo de Luna",
        ha="center",
        fontsize=8.6,
        color="#64748b",
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    return out
