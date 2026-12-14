"""Checks for the offline exercise. Alejandro Montejo de Luna."""
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
lab = runpy.run_path(str(ROOT / "scripts/mesa.py"))


class TestMesa(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = lab["data"]()

    def test_independent_recalculation(self):
        saved = json.loads((ROOT / "results/summary_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(len(self.p["cases"]), saved["n_submissions"])
        for name, result in self.p["metrics"].items():
            canonical = {"hybrid_qwen3b": "hybrid_checks_plus_qwen3b",
                         "hybrid_posthoc_qwen3b": "hybrid_posthoc_ast_qwen3b"}.get(name, name)
            ref = saved["systems"][canonical]
            self.assertEqual(result["qwk"], ref["qwk"])
            self.assertAlmostEqual(result["mae"], ref["mae_12"])
            self.assertEqual(100 * result["exact"] / len(self.p["cases"]), ref["exact_agreement_pct"])
        self.assertEqual(self.p["metrics"]["hybrid_posthoc_qwen3b"]["exact"], 8)
        self.assertEqual(sum(r["draft"] == r["ref"] for r in self.p["cases"]), 4)

    def test_cost_of_additional_reviews(self):
        base, extended = self.p["scenarios"]["6"]
        self.assertEqual(base["missed"], ["SUB-08", "SUB-12", "SUB-14"])
        self.assertEqual((len(base["queue"]), len(extended["queue"])), (11, 17))
        self.assertEqual(len(base["disagreements"]), 5)
        self.assertEqual(extended["missed"], [])
        self.assertEqual(len(self.p["scenarios"]["7"][0]["disagreements"]), 2)
        self.assertEqual(self.p["scenarios"]["7"][0]["missed"], [])

    def test_keys_do_not_select_the_queue(self):
        cases = [dict(c, ref=[0, 0, 0, 0]) for c in self.p["cases"]]
        for k, scenarios in self.p["scenarios"].items():
            self.assertEqual(scenarios[0]["disagreements"], scenarios[1]["disagreements"])
            for i, example in enumerate(scenarios):
                self.assertEqual(lab["replay"](cases, int(k), bool(i))["queue"], example["queue"])
                self.assertEqual(set(example["missed"]), set(example["disagreements"])-set(example["queue"]))

    def test_limits_and_boundaries(self):
        self.assertIsNone(lab["qwk"]([2], [2]))
        self.assertEqual(lab["qwk"]([1, 2], [2, 1]), -1)
        with self.assertRaises(ValueError):
            lab["replay"]([], 0)
        signals = {"uses_temporal_split": True, "uses_pipeline": True}
        self.assertFalse(lab["extra_check"](2, signals))
        self.assertFalse(lab["extra_check"](1, dict(signals, uses_pipeline=False)))
        self.assertTrue(lab["extra_check"](1, signals))

    def test_published_page(self):
        page = lab["render"](self.p)
        self.assertEqual(page, (ROOT / "docs/index.html").read_text(encoding="utf-8"))
        self.assertNotIn("__DATA__", page)
        self.assertNotIn("</script><script>", lab["render"]({"x": "</script><script>"}))
        self.assertEqual(page.count("</script>"), 1)
