# ¿Qué corregirías antes de enseñar la nota?

**Alejandro Montejo de Luna** · Formación docente y práctica de FP · [Mesa interactiva](index.html) · [Rúbrica íntegra](../src/rubric_grader/rubric.py)

## Una sesión de 50 minutos

Material para imprimir o usar sin conexión. Descarga [index.html](https://raw.githubusercontent.com/alexmontejodeluna/local-llm-rubric-grader-eval/main/docs/index.html) con «Guardar enlace como…» y ábrelo en el navegador. Los fragmentos se muestran como texto. Las selecciones se pierden al recargar. La clave está dentro del archivo, así que esta actividad sirve para practicar, no para examinar.

| Minutos | Trabajo de cada pareja | Evidencia para la puesta en común |
|---|---|---|
| 0–5 | Leer el encargo y acordar qué datos existirían antes del impago. | Una columna que no se debe usar y el motivo. |
| 5–20 | Puntuar SUB-12 por separado sin consultar la sugerencia. Revisar la lista de columnas y dónde se ajustan las transformaciones. | Cuatro notas y una línea de evidencia para cada una. |
| 20–30 | Revelar el borrador. Probar SUB-14 y confrontar el texto con el uso de validación. | Una observación de la IA que se corrige y otra que se mantiene. |
| 30–45 | Probar el corte en 6 y después en 7. Decidir qué priorizar si hay tiempo para 11 revisiones detalladas. | Número de discrepancias no priorizadas, carga adicional y limitación. |
| 45–50 | Cada pareja defiende una decisión y propone una mejora verificable. | Acta breve firmada por el equipo de práctica con un alias ficticio. |

**Plantilla de acta** · Caso ____ · Criterio ____ · Evidencia literal ____ · Discrepancia ____ · Cambio propuesto ____ · Qué comprobar antes de aceptar ____.

**Objetivo observable**. Reconstruir qué información estaba disponible en cada fase de un modelo supervisado y justificar una revisión. Relación parcial con el RA 3 del módulo 5072, especialmente b), d) y g), sobre selección de datos, validación y riesgos. Véanse el [anexo I del RD 279/2021](https://www.boe.es/buscar/doc.php?id=BOE-A-2021-7686#ai) y la [modificación del RD 497/2024](https://www.boe.es/buscar/doc.php?id=BOE-A-2024-10682). Los tiempos, los cortes y las escalas son decisiones didácticas propias.

## Clave razonada para quien facilita

- **SUB-12**. El borrador asigna 3/12 y dice que falta Pipeline. El código ajusta la imputación y el escalado en `tr[cols]` y las columnas excluyen la información posterior al impago. El reparto de referencia es 3, 1, 0, 2. Sí falta buscar el umbral por costes. La clave tampoco es infalible. El uso de recall junto a accuracy hace defendible un 2 en C2 según la rúbrica. Registrar esa objeción sin reescribir la referencia permite discutir el instrumento.
- **SUB-14**. La explicación anuncia validación, pero el código solo crea entrenamiento y prueba. Se usa el umbral teórico y falta comprobarlo sobre validación. Pedir al grupo que especifique qué datos separaría antes de tocar el test.
- **SUB-15**. Hay 9/12 en ambas columnas. La clave da 3, 2, 2, 2 y el borrador 2, 3, 2, 2. Para la devolución importa en qué criterio se perdió el punto.
- **Revisión**. Con 11 plazas conservaría las alertas existentes y dejaría constancia del riesgo residual. Si se amplía la capacidad a 17 se añaden seis casos por una señal observable, tres de ellos cambian de lado en el corte 6. La propuesta solo cambia el orden de atención. Nadie recibe una nota automática.

Para evaluar la defensa, usa 0, 1 o 2 puntos en cada dimensión. En **evidencia**, 0 si repite la sugerencia, 1 si identifica el elemento y 2 si cita la línea y su efecto. En **decisión**, 0 si omite el corte, 1 si cuenta las discrepancias y 2 si añade el coste de revisión. En **límites**, 0 si generaliza, 1 si menciona la simulación y 2 si propone congelar la regla y contrastarla en casos inéditos con dos evaluadores independientes. Las tres dimensiones son formativas y distintas de la rúbrica de programación.

## Cómo auditar el resultado

```bash
python scripts/mesa.py
python -m unittest discover -s tests -p test_mesa.py -v
```

Solo se necesita la biblioteca estándar de Python. El script empareja por identificador las entregas y las predicciones locales ya registradas, valida las sumas y reconstruye la página. No vuelve a inferir con Qwen. La kappa cuadrática ponderada es uno menos el cociente entre el error cuadrático medio observado y el de todas las parejas posibles de ambas listas. Una kappa alta no da un porcentaje de aciertos.

| Corte inclusivo | Diferencias de decisión | Fuera de las 11 prioridades | Fuera de las 17 prioridades |
|---|---:|---:|---:|
| 5 | 4 | 3 | 0 |
| 6 | 5 | 3 | 0 |
| 7 | 2 | 0 | 0 |
| 8 | 3 | 0 | 0 |

Se fija la cola original registrada, incluso al variar el corte. Se añade una alerta si C1 vale como máximo 1 y el análisis del código detecta tanto Pipeline como partición temporal. La clave solo se usa para contrastar resultados. La regla se ideó tras examinar estos casos, por lo que su rendimiento fuera de aquí se desconoce. Las calificaciones de referencia proceden del [generador de casos](../scripts/build_synthetic_submissions.py). No hay observaciones independientes de docentes ni alumnado real.
