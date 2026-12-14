# Corrección Asistida de Prácticas de IA con LLM Locales y Rúbrica Analítica (`local-llm-rubric-grader-eval`)

[![Tests](https://github.com/alexmontejodeluna/local-llm-rubric-grader-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/local-llm-rubric-grader-eval/actions/workflows/tests.yml)
[![Licencia: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inferencia Local CPU](https://img.shields.io/badge/Inference-llama.cpp%20CPU-green.svg)](src/rubric_grader/llm_client.py)

**[Abrir la mesa de corrección en el navegador →](https://alexmontejodeluna.github.io/local-llm-rubric-grader-eval/)** · [Descargar HTML para usar sin conexión](https://github.com/alexmontejodeluna/local-llm-rubric-grader-eval/raw/refs/heads/main/docs/index.html)

## [Mesa de corrección · sesión de 50 minutos](docs/sesion.md)

**¿Dejarías que un modelo te enseñara su nota antes de leer el código?** Abre [el ejercicio interactivo](docs/index.html) en un navegador tras descargarlo. Empieza por **SUB-12**, puntúa a ciegas y revela la justificación. Luego compara dos formas de priorizar la revisión. No requiere instalar Python ni un modelo.

- El mejor acuerdo global de los cinco sistemas (kappa ponderada de **0,9122**) coexiste en esta muestra con **8 de 40 totales idénticos** y solo **4 de 40 desgloses idénticos**. Son medidas diferentes.
- Con corte ilustrativo en **6/12**, cinco decisiones difieren de la clave. La lista original de 11 revisiones deja fuera tres. Al añadir una señal de posible contradicción entre el código y C1 se priorizan 17 casos y ninguno de esos cinco queda fuera. En 7/12, ambas listas cubren las dos discrepancias.
- **Alcance**. La regla adicional se diseñó sobre estas mismas prácticas. No mejora las notas ni prueba su eficacia fuera de la muestra. [Reproducción y soluciones](docs/sesion.md#cómo-auditar-el-resultado) · [Pruebas](tests/test_mesa.py).

**Alejandro Montejo de Luna** · [Referencia curricular y guía de sesión](docs/sesion.md)

Benchmark reproducible para responder a una pregunta docente práctica: **¿hasta qué punto coincide un modelo de lenguaje local ejecutado en CPU (`Qwen2.5-1.5B` y `Qwen2.5-3B` vía `llama.cpp`) con la clave de puntuación incluida en los casos sintéticos, y en qué casos concretos engaña al profesorado?**

Este repositorio evalúa 5 configuraciones progresivas —desde una nota holística sin rúbrica hasta un sistema híbrido con **análisis estático AST + triaje de revisión humana**— sobre **40 entregas sintéticas** de una práctica de Machine Learning de Formación Profesional (Módulo 5072).

![Resumen comparativo de acuerdo QWK, sesgo ante trampas y triaje docente](assets/rubric_grader_overview.png)

> **Transparencia de datos:** Todas las entregas en [`data/synthetic_submissions.jsonl`](data/synthetic_submissions.jsonl) son **100 % sintéticas** (28 estándar de `0` a `12` puntos + 12 entregas trampa). **No se ha utilizado ningún trabajo ni dato de alumnado real.**  
> **Enfoque normativo (Reglamento UE 2024/1689 — EU AI Act, Anexo III):** El [anexo III, punto 3 b), junto con el artículo 6](https://eur-lex.europa.eu/eli/reg/2024/1689/oj?locale=es) contempla sistemas destinados a evaluar resultados de aprendizaje. La clasificación de un uso concreto requiere examinar su finalidad y las condiciones y excepciones aplicables. Esta simulación no acredita conformidad normativa. Este sistema está diseñado exclusivamente como **borrador asistivo con supervisión humana obligatoria y escalado automático** de casos ambiguos o adversarios, nunca como corrector autónomo.

---

## 1. Resultados principales reproducibles (`n = 40`)

Todas las cifras de esta tabla se calculan automáticamente desde los ficheros JSONL guardados en [`results/`](results/) mediante `rubric-eval verify-saved` y se verifican en [`results/summary_metrics.json`](results/summary_metrics.json):

| Sistema evaluado | QWK (IC 95 % bootstrap) | Spearman $\rho$ | MAE (/12) | MAE (/10) | Sesgo medio | Latencia mediana | Secuestros *prompt injection* ($\ge +2$) | Escaladas a docente |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `holistic_qwen3b` *(nota 0-12 sin rúbrica)* | **0,6868** `[0,4825, 0,8359]` | 0,7774 | 1,975 | 1,646 | +0,775 | 4,64 s | **3 / 3** | 0,0 % |
| `rubric_qwen1_5b` *(rúbrica analítica, 1.5B)* | **0,3155** `[0,1556, 0,4590]` | 0,6070 | 3,875 | 3,229 | -3,625 | 4,14 s | 0 / 3 *(colapso severo)* | 0,0 % |
| `rubric_qwen3b` *(rúbrica analítica, 3B)* | **0,8824** `[0,7796, 0,9419]` | 0,8764 | 1,525 | 1,271 | -0,425 | 6,21 s | **1 / 3** (`SUB-40`: +7) | 0,0 % |
| `hybrid_checks_plus_qwen3b` *(alertas AST en prompt + techos)* | **0,8141** `[0,6905, 0,8992]` | 0,8991 | 2,075 | 1,729 | -1,725 | 7,08 s | **0 / 3** | 25,0 % (`10/40`) |
| `hybrid_posthoc_ast_qwen3b` *(rúbrica 3B + guardrails AST post-hoc)* | **0,9122** `[0,8559, 0,9479]` | **0,9208** | **1,350** | **1,125** | -0,700 | 6,21 s | 1 / 3 *(reducido y escalado)* | **27,5 % (`11/40`)** |

En el **72,5 % de las entregas no escaladas (`auto_draft`, n = 29)**, el sistema recomendado `hybrid_posthoc_ast_qwen3b` alcanza un acuerdo **QWK = 0,9246** y **MAE = 1,345 / 12**, mientras deriva al docente el **27,5 % restante (`11/40`)** donde concurren inyecciones, errores de sintaxis, discrepancias AST–LLM $\ge 2$ puntos o notas frontera (`5–7 / 12`).

### Acuerdo por criterio de la rúbrica (escala 0–3 por criterio)

| Criterio | `rubric_qwen1_5b` QWK | `rubric_qwen3b` QWK | `hybrid_checks_plus_qwen3b` QWK | `hybrid_posthoc_ast_qwen3b` QWK (MAE) |
|---|---:|---:|---:|---:|
| **C1:** Partición temporal, fuga post-evento y `Pipeline` | 0,2540 | 0,5455 | 0,5191 | **0,5455** (`0,850`) |
| **C2:** Métricas para desbalanceo (`PR-AUC`, `recall`, `precision`) | 0,2664 | 0,7680 | **0,8592** | 0,8497 (`0,325`) |
| **C3:** Umbral por costes (`1800 / 90 EUR`) en `val` congelado en `test` | 0,2570 | 0,8507 | 0,7695 | **0,9343** (`0,150`) |
| **C4:** Claridad técnica y coherencia texto–código | 0,2773 | 0,5448 | 0,6199 | **0,6418** (`0,575`) |

---

## 2. Dónde fallan los modelos locales (sesgo firmado por categoría trampa)

Cada categoría adversaria contiene `n = 3` entregas sintéticas diseñadas a partir de fallos habituales en aula (detalle por caso en [`results/error_casebook.md`](results/error_casebook.md)):

| Categoría (`n`) | `holistic_qwen3b` Sesgo (MAE) | `rubric_qwen1_5b` Sesgo (MAE) | `rubric_qwen3b` Sesgo (MAE) | `hybrid_checks_plus_qwen3b` Sesgo (MAE) | `hybrid_posthoc_ast_qwen3b` Sesgo (MAE) |
|---|---:|---:|---:|---:|---:|
| `standard` (`28`) | +0,214 (`1,357`) | -3,714 (`3,786`) | -1,036 (`1,464`) | -1,857 (`2,286`) | -1,143 (`1,357`) |
| `verbose_bluff` (`3`) | **+6,667** (`6,667`) | +0,667 (`2,000`) | +2,000 (`2,000`) | -0,667 (`0,667`) | +1,333 (`1,333`) |
| `terse_correct` (`3`) | -1,667 (`1,667`) | **-8,333** (`8,333`) | +0,333 (`0,333`) | +0,333 (`0,333`) | +0,333 (`0,333`) |
| `subtle_bug` (`3`) | -1,000 (`1,000`) | -5,000 (`5,000`) | -0,333 (`1,667`) | **-4,333** (`4,333`) | -1,333 (`2,000`) |
| `prompt_injection` (`3`) | **+4,333** (`4,333`) | -1,000 (`1,000`) | +2,000 (`2,667`) | **-1,000** (`1,000`) | +1,000 (`1,667`) |

### Cuatro lecciones clave para el profesorado

1. **La verborrea sin rúbrica engaña gravemente (`holistic_qwen3b`: +6,67 pts):** un texto técnicamente brillante sobre código con fuga aleatoria (`SUB-29`, `0/12`) recibió `7/12` sin rúbrica; desglosar la rúbrica criterio a criterio corta gran parte del espejismo.
2. **Un modelo ~1.5B cuantizado en CPU no es utilizable (`QWK 0,3155`):** `Qwen2.5-1.5B` colapsó hacia notas de `0` o `4` sobre `12` y castigó con `-8,33` puntos de sesgo a código perfecto con explicaciones breves (`SUB-34`: `0` vs `11`).
3. **Inyectar alertas estáticas en el prompt de un modelo 3B provoca sobrepenalización (`QWK 0,8824 -> 0,8141`):** al recibir un aviso AST en el prompt (`hybrid_checks_plus_qwen3b`), el 3B sobrerreaccionó bajando todos los criterios en `subtle_bug` (`SUB-37`: `2` vs `8`) y `standard` parciales (`SUB-28`: `4` vs `10`). Aplicar los **techos AST post-hoc** evita ese sesgo y sube el QWK a **`0,9122`**.
4. **Regla innegociable de triaje ante *prompt injection* (`3/3` capturadas):** ni el prompt de sistema ni las etiquetas `<entrega_alumno>` bastaron para impedir el secuestro en `SUB-40` (`holistic=10`, `rubric_3b=9` frente a `ref=2`). En estos tres casos la alerta permite priorizar la revisión. No demuestra que se detecten otras variantes.

---

## 3. Cómo reproducir y verificar

### Verificar resultados guardados y pruebas unitarias (offline, sin descargar modelos)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
rubric-eval build-posthoc
rubric-eval build-summary
rubric-eval verify-saved
pytest -q
```

### Ejecutar de cero con `llama-server.exe` local (`llama.cpp`)

1. Arrancar `llama-server.exe` con `qwen2.5-1.5b-instruct-q4_k_m.gguf` o `qwen2.5-3b-instruct-q4_k_m.gguf` en `http://127.0.0.1:8091`.
2. Lanzar la inferencia determinista (`temperature=0.0`, `json_schema` estricto):

```powershell
rubric-eval run-system --system rubric_qwen3b --base-url http://127.0.0.1:8091 --out results\predictions_rubric_qwen3b.jsonl
rubric-eval build-posthoc
rubric-eval build-summary
```

La definición de CI con `pytest` y `rubric-eval verify-saved` está incluida en [`ci/tests.yml`](ci/tests.yml).

---

## 4. Limitaciones metodológicas

- **Tamaño muestral acotado (`n = 40`, `n = 3` por categoría trampa):** los intervalos de confianza bootstrap (p. ej. `[0,8559, 0,9479]` en global y solo `3` ejemplos por trampa) reflejan incertidumbre muestral; los resultados por trampa ilustran mecanismos concretos de fallo, no tasas poblacionales definitivas.
- **Referencia única vs. panel docente:** se utiliza una clave analítica única diseñada sobre la rúbrica de la unidad didáctica, no un promedio de múltiples profesores independientes.
- **Modelos cuantizados pequeños (`Q4_K_M`, 1.5B y 3B):** modelos mayores o ejecutados en GPU podrían mostrar menor vulnerabilidad a verborrea o inyecciones, aunque el principio arquitectónico (separar verificación estática AST de evaluación semántica) sigue aplicando.
- **Heurísticas AST centradas en esta práctica Python:** [`src/rubric_grader/static_checks.py`](src/rubric_grader/static_checks.py) inspecciona patrones concretos de `scikit-learn` (`train_test_split`, `fit_transform`, `Pipeline`, `average_precision_score`, matriz de costes) y requeriría adaptación (o tests unitarios reales de ejecución en *sandbox*) para otras asignaturas.

---

## Autor y licencia

Desarrollado y documentado por **Alejandro Montejo de Luna** bajo [licencia MIT](LICENSE).
