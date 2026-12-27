"""Regression and mutation checks using only public evidence."""
from pathlib import Path
import math
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/"scripts"))
from cqa_audit import FOLDER, audit, ndcg, read


class TestIndependentCQA(unittest.TestCase):
    def test_denominator_and_cutoff(self):
        self.assertAlmostEqual(ndcg(["a"], {"a", "b"}), 1/(1+1/math.log2(3)))
        self.assertEqual(ndcg(list("abcdefghijk"), {"k"}), 0)
        self.assertEqual(ndcg(list("abcdefghij"), set("abcdefghijkl")), 1)
        with self.assertRaises(ValueError):
            ndcg(["a", "a"], {"a"})
        with self.assertRaises(ValueError):
            ndcg(["a"], set())

    def test_full_archive(self):
        report, routing = audit()
        self.assertEqual(report["primary"]["positive"], 9)
        self.assertFalse(report["primary"]["stable"])
        self.assertAlmostEqual(report["primary"]["delta"], 0.0035602343087891234)
        self.assertAlmostEqual(routing["overall"]["assignment"], 0.004457438467714052)
        with self.assertRaises(ValueError):
            audit(case="unknown/42")

    def test_partition_and_margin(self):
        try:
            from cqa_trace import explain, partition
        except ModuleNotFoundError as err:
            if err.name != "numpy":
                raise
            self.skipTest("NumPy required for feature decomposition")
        stats = partition(read(FOLDER/"predictions.json"), read(FOLDER/"judgments.json")["positives"])
        self.assertEqual([stats[k] for k in ("uncovered", "observed_positive", "unobserved_only")],
                         [257, 352, 39])
        self.assertEqual([stats["hit10_" + k] for k in ("00", "01", "10", "11")], [287, 4, 2, 355])
        for q, a, b, sign in [("mathematica/15734", "47935", "27785", 1),
                               ("english/66453", "119303", "169505", -1)]:
            with redirect_stdout(StringIO()):
                parts = explain(q, [a, b])
            self.assertTrue(math.fsum(parts["context"]) * sign > 0 > math.fsum(parts["static"]) * sign)
            self.assertEqual(list(parts["static"][3:]), list(parts["context"][3:]))


if __name__ == "__main__":
    unittest.main()
