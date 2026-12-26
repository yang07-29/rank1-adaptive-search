"""Budget integrity, analytic control, and end-to-end cache replay tests."""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate  # noqa: E402
import policy  # noqa: E402


def sample(n):
    # Query q0 has the smallest relative gap. Input order is intentionally reversed.
    return {f"q{i}": {"d1": 100, "d2": 99 - i, "d3": 10, "d4": 0}
            for i in reversed(range(n))}


class PlanTest(unittest.TestCase):
    def test_budget_and_ties(self):
        run = sample(5)
        run["q1"] = dict(run["q0"])
        _, _, plans, cfg = policy.make_plans(run, 2, 4, Fraction(1, 5), [19, 20, 21])
        self.assertEqual(plans["adaptive"]["q0"], 4)
        self.assertEqual(plans["adaptive"]["q1"], 2)
        self.assertEqual(cfg["matched_uniform"], "balanced")
        for name in ("balanced", "adaptive", "random@19", "random@20", "random@21"):
            self.assertEqual(sum(plans[name].values()), 12)
        self.assertEqual(sorted(plans["balanced"].values()), [2, 2, 2, 3, 3])
        self.assertEqual(plans, policy.make_plans(dict(reversed(list(run.items()))),
                                                 2, 4, Fraction(1, 5), [19, 20, 21])[2])

    def test_default_k36_and_exact_20_percent(self):
        docs = {str(i): 100 - i for i in range(100)}
        run = {f"q{i}": docs for i in range(300)}
        _, _, plans, cfg = policy.make_plans(run, 20, 100, Fraction(1, 5), [1, 2])
        self.assertEqual(cfg["matched_uniform"], "fixed@36")
        self.assertEqual(cfg["deep_queries"], 60)
        for name in ("adaptive", "random@1", "random@2", "fixed@36"):
            self.assertEqual(sum(plans[name].values()), 10800)
        self.assertNotEqual(plans["random@1"], plans["random@2"])

    def test_gap_normalization_and_invalid_plans(self):
        run = {"zero": {"x": 0.0, "y": 0.0}, "negative": {"x": -10, "y": -11}}
        _, gaps, _, _ = policy.make_plans(run, 1, 2, Fraction(1, 2), [1])
        self.assertEqual(gaps, {"zero": 0.0, "negative": 0.1})
        for low, high, frac, seeds in [(1, 2, 1, [1]), (1, 3, .3, [1]),
                                      (2, 2, .3, [1]), (1, 2, .3, [1, 1])]:
            with self.assertRaises(ValueError):
                policy.make_plans(run, low, high, frac, seeds)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.run = sample(5)
        self.run_path = self.base / "run.json"
        self.run_path.write_text(json.dumps(self.run), encoding="utf-8")
        self.qrels = self.base / "test.tsv"
        self.qrels.write_text("query-id\tcorpus-id\tscore\n"
                              + "".join(f"{q}\td4\t1\n" for q in self.run), encoding="utf-8")
        self.scores = self.base / "scores.jsonl"
        self.scores.write_text(
            "".join(json.dumps({"qid": q, "docid": d, "score": float(d == "d4"),
                                "tokens": 2, "seconds": 0.1}) + "\n"
                    for q, docs in self.run.items() for d in docs), encoding="utf-8")
        self.common = ["--run", str(self.run_path), "--qrels", str(self.qrels),
                       "--bootstrap", "100"]
        self.output = self.base / "results"

    def replay(self, *extra):
        args = self.common + ["--low-k", "2", "--high-k", "4", "--out-dir", str(self.output)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            policy.main(args + list(extra))
        return json.loads((self.output / "summary.json").read_text(encoding="utf-8"))

    def test_label_free_selection_and_candidate_only(self):
        result = self.replay()
        self.assertEqual(result["mode"], "candidate_only")
        self.assertEqual(result["systems"]["adaptive"]["planned_pairs"], 12)
        self.assertEqual(result["systems"]["adaptive"]["scored_pairs"], 0)
        self.assertTrue(result["comparisons"]["balanced"]["same_pair_budget"])
        self.assertFalse(result["comparisons"]["fixed@2"]["same_pair_budget"])
        before = (self.output / "policy.json").read_text(encoding="utf-8")
        self.qrels.write_text(self.qrels.read_text(encoding="utf-8").replace("d4", "d1"),
                              encoding="utf-8")
        self.replay()
        self.assertEqual(before, (self.output / "policy.json").read_text(encoding="utf-8"))

    def test_exact_random_expectation_and_evaluator_parity(self):
        result = self.replay("--scores", str(self.scores))
        self.assertEqual(result["mode"], "rerank")
        adaptive = result["systems"]["adaptive"]
        self.assertEqual(adaptive["tokens"], 24)
        self.assertAlmostEqual(adaptive["seconds"], 1.2)
        self.assertEqual(adaptive["ndcg@10"], 0.2)
        with (self.output / "per_query.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        outcomes = {(r["system"], r["qid"]): float(r["ndcg@10"]) for r in rows}
        all_assignments = [
            fmean(outcomes["fixed@4" if q == deep else "fixed@2", q] for q in self.run)
            for deep in self.run
        ]
        self.assertAlmostEqual(result["systems"]["random_expected"]["ndcg@10"],
                               fmean(all_assignments))
        self.assertEqual(result["comparisons"]["fixed@4"]["ndcg@10"]["delta"], -0.8)
        self.assertEqual(result["comparisons"]["fixed@4"]["ndcg@10"]["losses"], 4)
        with redirect_stdout(io.StringIO()):
            evaluate.main(self.common + ["--scores", str(self.scores), "--top-k", "4",
                          "--policy", str(self.output / "policy.json"), "--out-dir", str(self.base)])
        replay = json.loads((self.base / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(replay["systems"]["policy"], adaptive)

    def test_incomplete_cache_rejected_even_for_easy_query(self):
        lines = self.scores.read_text(encoding="utf-8").splitlines()
        del lines[3]
        self.scores.write_text("\n".join(lines), encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.replay("--scores", str(self.scores))
        # Explicit subset evaluation must not require unused query scores.
        self.scores.write_text("\n".join(lines[:3] + [json.dumps(
            {"qid": "q4", "docid": "d4", "score": 1.0})]), encoding="utf-8")
        data = self.replay("--scores", str(self.scores), "--limit", "1")
        self.assertEqual(data["n_queries"], 1)
        self.assertEqual(data["policy"]["deep_queries"], 0)
        self.assertEqual(data["systems"]["random_expected"]["tokens"], 4)


if __name__ == "__main__":
    unittest.main()
