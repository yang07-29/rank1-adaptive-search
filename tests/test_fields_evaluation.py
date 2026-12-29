import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldlab.statistics_ir import connected, grouped_bootstrap, measure, comparisons, metrics_summary
from fieldlab.report import budget
from evaluate import metrics


class StatisticsTests(unittest.TestCase):
    def test_shared_relevant_document_is_transitive(self):
        groups = connected([{"a": 1}, {"b": 1}, {"b": 1, "c": 1}, {"c": 1}, {"z": 1}])
        self.assertEqual(len(set(groups)), 3)
        self.assertEqual(groups[1], groups[3])
        self.assertNotEqual(groups[0], groups[1])

    def test_outside_candidate_counts_in_idcg(self):
        ids = list(range(20))
        for positives in ({0: 1, 47: 1}, {2: 1, 3: 1, 11: 1}, {54: 1}, {i: 1 for i in range(30)}):
            row = measure(ids, positives)
            legacy = metrics(ids, positives)
            self.assertAlmostEqual(row[0], legacy["ndcg@10"])
            self.assertAlmostEqual(row[1], legacy["mrr@10"])
            self.assertAlmostEqual(row[2], legacy["recall@10"])
            self.assertAlmostEqual(row[3], legacy["candidate_recall"])
            self.assertAlmostEqual(row[6], legacy["oracle_ndcg@10"])
        self.assertAlmostEqual(measure(ids, {1: 1, 3: 1})[-1], 0.5)
        with self.assertRaises(ValueError):
            measure(ids, {})

    def test_weighting_and_paired_constant(self):
        a = np.ones((2, 2))
        b = np.full((7, 2), -0.5)
        band = grouped_bootstrap([a, b], reps=333)
        self.assertTrue(np.allclose(band, 0.25))
        by = {"a": {"v": a[:, 0]}, "b": {"v": b[:, 0]}}
        answers = {"a": [{k: 1} for k in range(2)], "b": [{k: 1} for k in range(7)]}
        result = comparisons(by, answers, reps=333)["v"]
        self.assertAlmostEqual(result["delta"], 0.25)
        self.assertAlmostEqual(result["micro"], -1.5 / 9)
        self.assertEqual((result["wins"], result["losses"]), (2, 7))
        self.assertFalse(result["passes_rule"])
        summary = metrics_summary({"a": a[:, None, :], "b": b[:, None, :]}, columns=("x", "y"))
        self.assertAlmostEqual(summary[0]["macro"]["x"], 0.25)
        self.assertAlmostEqual(summary[0]["micro"]["x"], -1.5 / 9)

    def test_cluster_resampling_retains_query_denominator(self):
        x = np.array([[1.0], [1.0], [1.0], [-1.0]])
        labels = np.array([0, 0, 0, 1])
        low, high = grouped_bootstrap([x], [labels], reps=500)[0]
        self.assertEqual((low, high), (-1.0, 1.0))
        np.testing.assert_allclose(grouped_bootstrap([x], [np.zeros(4, dtype=int)], reps=51), 0.5)

    def test_odd_exact_six_oracle_matches_exhaustive_enumeration(self):
        rng = np.random.default_rng(91)
        for n in (1, 2, 4, 5, 7):
            outcomes = {"fixed" + str(k): rng.uniform(size=n) for k in (2, 6, 10)}
            counts = [2] * (n // 2) + [10] * (n // 2) + [6] * (n % 2)
            a = {
                q: dict(tokens=[5] * 10, counts=dict(probe6=c, blind6=c, token_cap=2))
                for q, c in enumerate(counts)
            }
            _, expected, best = budget(outcomes, a, 0, list(a))
            values = [
                np.mean([outcomes["fixed" + str(k)][i] for i, k in enumerate(sel)])
                for sel in set(itertools.permutations(counts))
            ]
            self.assertAlmostEqual(best, max(values))
            self.assertAlmostEqual(expected.mean(), np.mean(values))


if __name__ == "__main__":
    unittest.main()
