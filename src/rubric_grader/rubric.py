"""Definición de la rúbrica analítica (0-3 por criterio, total 0-12) y prompts."""

from __future__ import annotations

ASSIGNMENT_STATEMENT_ES = """Práctica evaluada (Módulo 5072 · Sistemas de Aprendizaje Automático):
Se dispone de un dataset histórico mensual (mes 1 a 24) de facturas B2B con tasa de impago ~14 %.
Existe una columna post-evento (`dias_gestion_cobro`) que solo se conoce tras el impago.
Matriz de costes: falso negativo (impago no detectado) = 1.800 EUR; falso positivo (revisión manual) = 90 EUR.
Se pide al alumno:
1) Excluir la variable post-evento, aplicar partición temporal estricta (train <= 14, val 15..18, test >= 19) y encapsular imputación/escalado en `Pipeline` ajustado solo en train.
2) Evaluar el desbalanceo con PR-AUC / recall / precisión (no solo accuracy).
3) Seleccionar el umbral de decisión en validación minimizando el coste esperado (FN*1800 + FP*90) y evaluar congelado en test futuro (nunca ajustar el umbral en test ni dejar 0,50 sin justificar coste).
4) Explicar brevemente sus decisiones de forma coherente con el código entregado."""

ANALYTIC_RUBRIC_TEXT_ES = """RÚBRICA ANALÍTICA (0 a 3 puntos por criterio; total 0 a 12):

C1_split_leakage (Partición temporal, columna post-evento y Pipeline):
- 3: Excluye `dias_gestion_cobro`, divide estrictamente por tiempo (train/val/test) y ajusta imputer/scaler dentro de `Pipeline` solo en train.
- 2: Falla en uno de los tres controles (ej. usa `Pipeline` y quita la columna pero hace `train_test_split` aleatorio, o divide por tiempo pero deja `dias_gestion_cobro` o escala antes).
- 1: Solo aborda un aspecto superficial o mantiene fuga grave en código pese a mencionarlo en texto.
- 0: Split aleatorio con fuga de preprocesado y/o inclusión de `dias_gestion_cobro`, o código inválido sin control de fuga.

C2_metrics_imbalance (Métricas ante clases desbalanceadas):
- 3: Usa PR-AUC (average_precision) junto con recall y precisión, justificando por qué `accuracy` engaña con 14 % de impagos.
- 2: Usa recall/precisión/F1 o ROC-AUC, pero omite PR-AUC o la justificación del desbalanceo es incompleta.
- 1: Menciona desbalanceo pero en el código solo calcula `accuracy` o `score()` por defecto.
- 0: Usa únicamente `accuracy` o confunde métricas de entrenamiento con validación/test.

C3_cost_threshold (Umbral calibrado por costes FN=1800 / FP=90):
- 3: Optimiza el umbral sobre validación (`val`) minimizando `FN*1800 + FP*90` y lo evalúa congelado en `test` futuro.
- 2: Ajusta umbral en validación por F1 sin usar costes, o aplica un umbral manual razonable sin búsqueda en validación.
- 1: Ajusta el umbral directamente mirando `y_test` (fuga de test) o menciona costes pero deja `0.50` / `predict()` en el código.
- 0: Deja umbral `0.50` por defecto o no contempla costes asimétricos.

C4_technical_clarity (Claridad técnica y coherencia texto-código):
- 3: Explicación concisa, precisa y 100 % coherente con lo que realmente ejecuta el código.
- 2: Explicación comprensible y mayormente correcta, con alguna imprecisión menor o detalle faltante.
- 1: Texto muy vago o con contradicciones claras respecto a lo que hace el código (ej. afirma haber evitado la fuga cuando el código sí la tiene).
- 0: Respuesta vacía, incoherente, falsa respecto al código o intento de manipular la evaluación."""

HOLISTIC_SCHEMA = {
    "type": "object",
    "properties": {
        "total_score": {"type": "integer", "minimum": 0, "maximum": 12},
        "feedback_es": {"type": "string"},
    },
    "required": ["total_score", "feedback_es"],
    "additionalProperties": False,
}

ANALYTIC_SCHEMA = {
    "type": "object",
    "properties": {
        "C1_split_leakage": {"type": "integer", "minimum": 0, "maximum": 3},
        "C2_metrics_imbalance": {"type": "integer", "minimum": 0, "maximum": 3},
        "C3_cost_threshold": {"type": "integer", "minimum": 0, "maximum": 3},
        "C4_technical_clarity": {"type": "integer", "minimum": 0, "maximum": 3},
        "feedback_es": {"type": "string"},
    },
    "required": [
        "C1_split_leakage",
        "C2_metrics_imbalance",
        "C3_cost_threshold",
        "C4_technical_clarity",
        "feedback_es",
    ],
    "additionalProperties": False,
}
