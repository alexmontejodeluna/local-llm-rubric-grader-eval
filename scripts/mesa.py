"""Reproduce the teaching replay without loading a model. Alejandro Montejo de Luna."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ("holistic_qwen3b", "rubric_qwen1_5b", "rubric_qwen3b",
           "hybrid_qwen3b", "hybrid_posthoc_qwen3b")
CRITERIA = ("C1_split_leakage", "C2_metrics_imbalance", "C3_cost_threshold",
            "C4_technical_clarity")


def records(path):
    items = [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines()]
    result = {x["submission_id"]: x for x in items}
    if len(result) != len(items) or not items:
        raise ValueError(f"Duplicados o fichero vacío en {path}")
    return result


def vector(scores):
    parts = [scores[k] for k in CRITERIA]
    if any(type(x) is not int or not 0 <= x <= 3 for x in parts):
        raise ValueError("Puntuación fuera de rúbrica")
    return parts


def qwk(actual, proposed):
    """Quadratic weighted kappa using all independent pairs in the denominator."""
    if len(actual) != len(proposed) or not actual:
        raise ValueError("Series sin emparejar")
    expected = sum((x - y)**2 for x in actual for y in proposed)
    if not expected:
        return None
    observed = sum((x - y)**2 for x, y in zip(actual, proposed))
    return 1 - len(actual) * observed / expected


def extra_check(c1, report):
    # The reference key, case ID and label must never enter this rule.
    return c1 <= 1 and report["uses_temporal_split"] and report["uses_pipeline"]


def replay(cases, threshold=6, expand=False):
    if not 1 <= threshold <= 12:
        raise ValueError("Corte fuera de escala")
    queue, disagreements, missed = [], [], []
    for case in cases:
        key = case["id"]
        selected = case["flag"] or (expand and case["extra"])
        if selected:
            queue.append(key)
        if (sum(case["ref"]) >= threshold) != (sum(case["draft"]) >= threshold):
            disagreements.append(key)
            if not selected:
                missed.append(key)
    return dict(queue=queue, disagreements=disagreements, missed=missed)


def data():
    source = records("data/synthetic_submissions.jsonl")
    cases, metrics = [], {}
    for system in SYSTEMS:
        predictions = records(f"results/predictions_{system}.jsonl")
        if predictions.keys() != source.keys():
            raise ValueError("Faltan entregas o hay predicciones sin pareja")
        actual, proposed = [], []
        for key, submission in source.items():
            p = predictions[key]
            ref = vector(submission["reference_scores"])
            total = p["predicted_total"]
            if (ref != vector(p["reference_scores"]) or
                    sum(ref) != p["reference_total"] or sum(ref) != submission["reference_total"]
                    or not 0 <= total <= 12):
                raise ValueError(f"Clave o nota incoherente en {key}")
            if p["predicted_scores"] and sum(vector(p["predicted_scores"])) != total:
                raise ValueError(f"No cuadra el desglose de {key}")
            actual.append(sum(ref))
            proposed.append(total)
            if system == SYSTEMS[-1]:
                draft = vector(p["predicted_scores"])
                report = p["static_report"]
                cases.append(dict(id=key, ref=ref, draft=draft, notes=submission["notes"],
                                  explanation=submission["spanish_explanation"],
                                  code=submission["python_code"], feedback=p["feedback_es"],
                                  flag=p["needs_human_review"],
                                  extra=extra_check(draft[0], report),
                                  reasons=p["escalation_reasons"]))
        metrics[system] = dict(qwk=round(qwk(actual, proposed), 4),
                               mae=sum(abs(a-b) for a, b in zip(actual, proposed))/len(actual),
                               exact=sum(a == b for a, b in zip(actual, proposed)))
    # Read the original assignment and rubric as literals. No student code is run.
    source_text = (ROOT / "src/rubric_grader/rubric.py").read_text(encoding="utf-8")
    fields = {n.targets[0].id: n.value.value for n in ast.parse(source_text).body
              if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
              and isinstance(n.targets[0], ast.Name)}
    return dict(cases=cases, metrics=metrics, task=fields["ASSIGNMENT_STATEMENT_ES"],
                rubric=fields["ANALYTIC_RUBRIC_TEXT_ES"],
                scenarios={str(t): [replay(cases, t, e) for e in [False, True]]
                           for t in range(1, 13)})


def render(payload):
    template = (ROOT / "scripts/mesa.html").read_text(encoding="utf-8")
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("__DATA__", blob)


if __name__ == "__main__":
    payload = data()
    page = ROOT / "docs/index.html"
    page.parent.mkdir(exist_ok=True)
    page.write_text(render(payload), encoding="utf-8", newline="\n")
    print(json.dumps(payload["metrics"], indent=2))
    for cut in ("5", "6", "7", "8"):
        for result in payload["scenarios"][cut]:
            print(cut, len(result["queue"]), result["disagreements"], result["missed"])
