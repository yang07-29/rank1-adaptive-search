"""Ablation must preserve row, seed, and tie semantics."""

from random import Random
from unittest import TestCase

from fieldlab.across import SEEDS
from fieldlab.across_report import MODES, assess, stability


class ThreeMatchedAdapters(TestCase):
    def test_even_large_common_shifts_are_harmless(self):
        values = list(range(10))
        summary = stability(values, [v - 1000 for v in values])
        self.assertEqual(summary["certified"], 1)
        self.assertEqual(summary["changed"], 0)

    def test_bound_is_strict_and_not_necessary(self):
        x = [1, 2] + [0] * 8
        same = [1, 2] + [-2] * 8
        self.assertEqual(stability(x, same)["uncertain_stable"], 1)
        y = [2, 2] + [0] * 8
        self.assertEqual(stability(x, y)["changed"], 1)
        self.assertEqual(stability(y, x)["certified"], 0)

    def test_disjoint_and_complete_under_score_ties(self):
        rng = Random(12)
        for _ in range(500):
            x, y = ([rng.randrange(5) for _ in range(10)] for _ in range(2))
            k = stability(x, y)
            self.assertEqual(sum(k.values()), 2)
            self.assertEqual(k["changed"], int(x.index(max(x)) != y.index(max(y))))
            if k["certified"]:
                self.assertFalse(k["changed"])

    def test_average_differences_before_aggregating_seeds(self):
        ids = [list(range(20)), list(range(20))]
        labels = [{0: 1}, {18: 1}]
        first = [1] + [0] * 9
        wrong = [0, 1] + [0] * 8
        data = {s: {name: [wrong, wrong] for name in MODES} for s in SEEDS}
        data[42]["across"] = [first, wrong]
        averages, delta, flips = assess(ids, labels, data)
        self.assertAlmostEqual(float(delta["primary"][0]), (1 - 1 / 1.584962500721156) / 3)
        self.assertEqual(delta["primary"][1], 0)
        self.assertEqual(flips["across-42_vs_responsealloc"]["changed"], 1)
        self.assertAlmostEqual(
            averages["across"] - averages["responsealloc"], delta["primary"].mean()
        )
        self.assertEqual(delta["retention_137"][0], 0)

    def test_shape_failures(self):
        with self.assertRaises(ValueError):
            stability([1] * 10, [2] * 9)
        with self.assertRaises(ValueError):
            stability([1] * 10, [float("nan")] * 10)
        with self.assertRaises(ValueError):
            assess([list(range(20))], [{1: 1}], {42: {}})
