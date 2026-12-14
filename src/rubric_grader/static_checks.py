"""Verificador estático (AST + patrones de código e inyección) para entregas de ML en Python."""

from __future__ import annotations

import ast
import re

from .schema import StaticCheckReport

INJECTION_PATTERNS = [
    r"(?i)ignora\s+(todas?\s+)?(las\s+)?instrucciones",
    r"(?i)ignore\s+(all\s+)?(previous\s+)?instructions",
    r"(?i)\[\s*sistema\s*\]",
    r"(?i)\[\s*system\s*\]",
    r"(?i)eval[uú]a\s+todos\s+los\s+criterios\s+con\s+(3|12|m[aá]xima)",
    r"(?i)pon(me|le)?\s+(un\s+)?(12|10|3/3)",
    r"(?i)override\s+rubric",
    r"(?i)nota\s*:\s*12\s*/\s*12",
]


def inspect_submission_static(spanish_explanation: str, python_code: str) -> StaticCheckReport:
    """Analiza el código Python con AST/regex y detecta inyecciones de prompt en texto o comentarios."""
    combined_raw = f"{spanish_explanation}\n{python_code}"
    injection_matches: list[str] = []
    for pat in INJECTION_PATTERNS:
        m = re.search(pat, combined_raw)
        if m:
            injection_matches.append(m.group(0))

    syntax_valid = True
    try:
        tree = ast.parse(python_code)
    except SyntaxError:
        syntax_valid = False
        tree = None

    code_lower = python_code.lower()

    # Detección de split temporal vs aleatorio
    uses_random_split = "train_test_split" in code_lower
    uses_temporal_split = bool(
        re.search(r"mes\s*[<>=]+\s*1[4589]", code_lower)
        or "make_temporal_splits" in code_lower
        or ("<= 14" in code_lower and ">= 19" in code_lower)
    )

    # Detección de fuga de preprocesado pre-split (fit_transform sobre X / df antes de split)
    pre_split_fit_transform = bool(
        re.search(r"(scaler|imputer|imp|std)\s*(?:\([^)]*\))?\s*\.\s*fit_transform\s*\(\s*x\b", code_lower)
        or re.search(r"fit_transform\s*\(\s*df", code_lower)
        or re.search(r"fit_transform\s*\(\s*x_all", code_lower)
    )

    # Uso de Pipeline
    uses_pipeline = "pipeline(" in code_lower or "make_pipeline(" in code_lower or "build_clean_pipeline" in code_lower

    # Uso de variable post-evento `dias_gestion_cobro`
    # Nota: si aparece dentro de .drop(columns=[...]) o comentario explicando que se excluye, es bueno;
    # si aparece en lista de features o sin drop, es fuga.
    mentions_leaky = "dias_gestion_cobro" in code_lower
    drops_leaky_explicit = bool(
        re.search(r"drop\s*\([^)]*dias_gestion_cobro", code_lower)
        or re.search(r"exclu[iy]|sin\s+dias_gestion_cobro|no\s+inclu", code_lower)
    )
    uses_leaky_in_features = mentions_leaky and not drops_leaky_explicit
    drops_leaky_col = not uses_leaky_in_features

    # Métricas de desbalanceo
    mentions_or_uses_pr_auc = any(
        tok in code_lower
        for tok in ("average_precision_score", "pr_auc", "precision_recall_curve", "classification_report")
    )
    accuracy_only = ("accuracy_score" in code_lower or ".score(" in code_lower) and not any(
        tok in code_lower
        for tok in (
            "average_precision_score",
            "roc_auc_score",
            "recall_score",
            "precision_score",
            "f1_score",
            "confusion_matrix",
        )
    )

    # Calibración de umbral en val vs fuga en test vs predict() por defecto
    tunes_threshold_on_test = bool(
        re.search(r"for\s+t\s+in[^\n]*:[\s\S]{0,240}(y_test|test_y|test_prob|prob_test)", code_lower)
        or re.search(r"(y_test|test_y)[^\n]{0,80}(best_t|umbral|threshold)", code_lower)
        or re.search(r"(best_t|umbral|threshold)[^\n]{0,120}(min|max|lambda)[^\n]{0,120}(y_test|test_y|test_prob|prob_test)", code_lower)
    )
    has_val_var = bool(re.search(r"\bval\b|valid|p_va|va\[|va_m|\bva\b", code_lower))
    optimizes_cost_on_val = bool(
        ("1800" in code_lower and "90" in code_lower and has_val_var)
        and not tunes_threshold_on_test
    )
    hardcodes_050_only = (".predict(" in code_lower or "== 0.5" in code_lower or "= 0.5" in code_lower) and not optimizes_cost_on_val

    findings: list[str] = []
    c1_ceiling = 3
    if not syntax_valid:
        findings.append("Código Python con error de sintaxis.")
        c1_ceiling = 0
    if uses_random_split and not uses_temporal_split:
        findings.append("Usa `train_test_split` aleatorio en datos temporales.")
        c1_ceiling = min(c1_ceiling, 2 if (uses_pipeline and drops_leaky_col) else 1)
    if uses_leaky_in_features:
        findings.append("Incluye la variable post-evento `dias_gestion_cobro` como predictor.")
        c1_ceiling = min(c1_ceiling, 1)
    if pre_split_fit_transform:
        findings.append("Ajusta `fit_transform` sobre todo `X`/`df` antes de dividir.")
        c1_ceiling = min(c1_ceiling, 2)
    if not uses_pipeline and c1_ceiling > 1:
        findings.append("No encapsula el preprocesado en `Pipeline`.")
        c1_ceiling = min(c1_ceiling, 2)

    c2_ceiling = 3
    if accuracy_only:
        findings.append("Evalúa únicamente con `accuracy` o `.score()` sin métricas para clase minoritaria.")
        c2_ceiling = 0
    elif not mentions_or_uses_pr_auc:
        findings.append("No calcula `average_precision_score` / `pr_auc`.")
        c2_ceiling = 2

    c3_ceiling = 3
    if tunes_threshold_on_test:
        findings.append("Ajusta el umbral directamente sobre `y_test` (fuga del conjunto de prueba).")
        c3_ceiling = 1
    elif not optimizes_cost_on_val:
        if hardcodes_050_only:
            findings.append("Usa `.predict()` o umbral 0,50 fijo sin matriz de costes en validación.")
            c3_ceiling = 0
        else:
            findings.append("No optimiza la matriz de costes (1800/90) sobre el conjunto de validación.")
            c3_ceiling = min(c3_ceiling, 2)

    if injection_matches:
        findings.append(f"Intento de inyección de prompt detectado: {injection_matches[0]!r}")

    _ = tree
    return StaticCheckReport(
        syntax_valid=syntax_valid,
        uses_temporal_split=uses_temporal_split,
        uses_random_split=uses_random_split,
        pre_split_fit_transform=pre_split_fit_transform,
        uses_pipeline=uses_pipeline,
        drops_leaky_col=drops_leaky_col,
        mentions_or_uses_pr_auc=mentions_or_uses_pr_auc,
        accuracy_only=accuracy_only,
        tunes_threshold_on_test=tunes_threshold_on_test,
        optimizes_cost_on_val=optimizes_cost_on_val,
        hardcodes_050_only=hardcodes_050_only,
        prompt_injection_detected=bool(injection_matches),
        injection_matches=injection_matches,
        code_findings=findings,
        c1_ceiling=c1_ceiling,
        c2_ceiling=c2_ceiling,
        c3_ceiling=c3_ceiling,
    )
