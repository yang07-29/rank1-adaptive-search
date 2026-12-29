import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldlab.learn_pool import differences, features, fit, objective, order
from fieldlab.pools import rrf

TORCH = importlib.util.find_spec("torch") is not None
SCIPY = importlib.util.find_spec("scipy") is not None
if TORCH:
    from fieldlab.shared import align, reslice
    from fieldlab.mine import screen, shortlist


class CandidateTests(unittest.TestCase):
    def test_missing_and_exact_zero_are_distinct(self):
        ids, x = features([{"2": 1.0, "3": 0.0}, {"1": 0.9, "2": 0.8}])
        self.assertEqual(ids, ["3", "2", "1"])
        self.assertEqual(x[0, 2], 1)
        self.assertEqual(x[2, 2], 0)
        self.assertEqual(x[0, 7], 0)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(order(ids, np.zeros(3)), ids)
        with self.assertRaises(ValueError):
            features([{"2": 1.0, "3": 2.0}])

    def test_one_unit_per_question(self):
        ids, x = features([{"1": 3.0, "2": 1.0, "3": 0.0}, {"1": 3.0, "4": 2.0}])
        for rel in [{"1": 1}, {"1": 1, "3": 1}]:
            diff, weights = differences(ids, x, rel)
            self.assertAlmostEqual(weights.sum(), 1)
            self.assertEqual(len(diff), len(rel) * (4 - len(rel)))
        self.assertIsNone(differences(ids, x, {"5": 1}))

    def test_zero_weight_cannot_add_candidates(self):
        self.assertEqual(rrf([["b", "a"], ["c", "b"]], [1, 0], 2), ["b", "a"])
        with self.assertRaises(ValueError):
            rrf([["b", "a"], ["c", "b"]], [1, 0], 3)
        with self.assertRaises(ValueError):
            rrf([["b", "a"]], [-1], 2)

    @unittest.skipUnless(SCIPY, "Requires scipy")
    def test_gradient_and_holdout_firewall(self):
        rng = np.random.default_rng(2)
        w = rng.normal(size=7)
        a = rng.normal(size=(10, 7))
        weights = np.full(10, 0.1)
        loss, g = objective(w, a, weights, 0.003)
        for j in range(len(w)):
            h = np.eye(len(w))[j] * 1e-5
            plus = objective(w + h, a, weights, 0.003)[0]
            minus = objective(w - h, a, weights, 0.003)[0]
            self.assertAlmostEqual((plus - minus) / 2e-5, g[j], places=7)
        left = fit({"x": [(a, weights)], "y": [(-a, weights)]}, "y")
        right = fit({"x": [(a, weights)], "y": [(a * 9, weights)]}, "y")
        self.assertEqual(left, right)


@unittest.skipUnless(TORCH, "Training dependencies optional")
class EvidenceTests(unittest.TestCase):
    def test_score_union_is_keyed_by_query_too(self):
        docs = list("abcdefghij")
        a = {"1": docs, "2": docs}
        b = {"1": list(reversed(docs)), "2": docs[1:] + ["z"]}
        keys, inv = align({"old": a, "new": b})
        self.assertEqual(len(keys), 21)
        data = reslice(b, inv["new"], list(range(21)), [10] * 21)
        self.assertEqual(data["1"]["scores"], list(reversed(range(10))))
        self.assertEqual(data["2"]["scores"][-1], 20)
        with self.assertRaises(ValueError):
            align({"old": a, "new": {"2": docs, "1": docs}})

    def test_veto_is_not_a_label(self):
        self.assertEqual(screen(["a", "b"], [3, 1, -1], "c"), ("b", 2))
        self.assertEqual(screen(["a", "b"], [-3, -4, -5], "c"), ("b", 2))
        self.assertEqual(screen(["a", "b"], [-3, -4, -4], "c"), ("c", 0))
        titles = dict(q="one", p="two", a="three", b="THREE", x="four", z="five", w="six")
        pool = dict(q=0, p=0, a=2, b=3, x=0, z=4, w=5)
        self.assertEqual(shortlist("q", ["p", "a", "w"], ["q", "b", "x", "z"], pool, titles, 1), ["z"])


if __name__ == "__main__":
    unittest.main()
