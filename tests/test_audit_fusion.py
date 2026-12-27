"""Regression tests for retrieval-matched controls and paired score drift."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from audit_fusion import ALL, MATCHED, diagnostics, drift, matched_order
from pairwise_rank import NAMES


class AuditFusionTest(unittest.TestCase):
    def test_query_independent_anchor_and_tie_order(self):
        x = np.zeros((3, 9))
        x[0, 0] = 1.
        x[1:, 1] = .5
        weights = dict.fromkeys(NAMES, 1.)
        ids = ["a", "10", "9"]
        out = matched_order(ids, x, "anchor", weights, None, [.5, 2., .5])
        self.assertEqual(out, ["9", "10", "a"])
        for policy in ("anchor", "feedback"):
            with self.assertRaises(ValueError):
                matched_order(ids, x, policy, weights, None, [1., 1., 1.])

    def test_score_differences_matched_by_id(self):
        def row(order):
            return {"q": dict(called=["a", "b"], order={
                name: order if name == "context" else ["a", "b"] for name in ALL})}
        before, after = row(["a", "b"]), row(["b", "a"])
        a, b = {"q": {"a": .5, "b": 1.}}, {"q": {"b": .75, "a": .5}}
        result = drift(a, b, before, after)
        self.assertEqual(result["changed_first_doc"]["context"], 1)
        self.assertEqual(result["changed_first_doc"]["anchor"], 0)
        self.assertEqual((result["pairs"], result["changed_scores"]), (2, 1))
        self.assertEqual((result["mean_abs_diff"], result["max_abs_diff"]), (.125, .25))
        with self.assertRaisesRegex(ValueError, "Unmatched calls"):
            drift(a, {"q": {"b": 1.}}, before, after)

    def test_frozen_archive_comparisons(self):
        report, rows = diagnostics(ROOT/"reports", "archive", "archived_bf16")
        self.assertEqual(len(rows), 648)
        for name in MATCHED:
            zero = name+"_zero"
            sys = report["systems"]
            self.assertEqual((sys[name]["qwen_pairs"], sys[zero]["qwen_pairs"]), (6480, 0))
            effect = report["comparisons"][name+":"+zero]
            self.assertAlmostEqual(sys[name]["ndcg@10"]-sys[zero]["ndcg@10"], effect["delta_ndcg@10"])
            self.assertEqual(sum(effect[k] for k in ("wins", "ties", "losses")), 648)
        comp = report["comparisons"]["context:anchor"]
        self.assertEqual((comp["wins"], comp["ties"], comp["losses"]), (61, 540, 47))
        self.assertAlmostEqual(comp["delta_ndcg@10"], .00442208906754)


if __name__ == "__main__":
    unittest.main()
