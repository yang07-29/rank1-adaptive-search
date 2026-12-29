"""Compare the polynomial certificate against permutation and grid enumeration."""

import itertools
from fractions import Fraction
import math
import random
import unittest

from fieldlab.policy import mix
from fieldlab.rank_stability import box_change, fused_winner, radius


def exhaustive(values, weight):
    """A proposed order needs every earlier score to be at least every later one.

    If the earlier document loses a stable tie the inequality must be strict.
    All constraints are feasible together iff every earlier upper bound reaches
    every later lower bound (strictly where needed). Work in doubled units.
    """
    ids = list(range(len(values)))
    current = mix(ids, values, weight)[0]
    best = None
    for order in itertools.permutations(ids):
        proxy = [-order.index(i) for i in ids]
        if mix(ids, proxy, weight)[0] == current:
            continue
        lower = (0, False)
        for i in range(len(order)):
            for a in order[:i]:
                b = order[i]
                lower = max(lower, (values[b] - values[a], a > b))
        best = lower if best is None else min(best, lower)
    if best is None:
        return None, False
    gap, strict = best
    return Fraction(gap) / 2, not strict


def grid(values, span, weight):
    """An independent exact oracle for small integer input intervals.

    With n+1 interior fractions per unit interval, any strict ordering can be
    embedded while keeping integer endpoints, including intervals of zero width.
    """
    scale = len(values) + 2
    ranges = [range(scale * (x - e), scale * (x + e) + 1) for x, e in zip(values, span)]
    ids = list(range(len(values)))
    old = mix(ids, values, weight)[0]
    return any(mix(ids, v, weight)[0] != old for v in itertools.product(*ranges))


class TopOne(unittest.TestCase):
    def test_all_small_permutations_and_both_ties(self):
        rng = random.Random(7)
        vectors = list(itertools.product((-1, 0, 1), repeat=3))
        vectors += [
            tuple(rng.randint(-4, 4) for _ in range(n)) for n in range(1, 7) for _ in range(6)
        ]
        weights = [0.0, 0.25, 0.5, 0.75, 1.0, 0.381]
        for vals in vectors:
            for weight in weights:
                result = radius(vals, weight)
                self.assertEqual(
                    (result.distance, result.attained), exhaustive(vals, weight), (vals, weight)
                )
                self.assertEqual(result.winner, mix(list(range(len(vals))), vals, weight)[0])
                if result.distance is None:
                    self.assertIsNone(result.example)
                    self.assertTrue(result.protects(10**8))
                else:
                    self.assertNotEqual(result.winner, fused_winner(result.example, weight))
                    error = max(abs(x - y) for x, y in zip(result.example, vals))
                    self.assertEqual(error == result.distance, result.attained)
                    self.assertEqual(result.protects(result.distance), not result.attained)
                    self.assertFalse(result.protects(error))

    def test_unequal_score_boxes(self):
        rng = random.Random(13)
        for _ in range(115):
            vals = [rng.randint(-3, 3) for _ in range(3)]
            span = [rng.randint(0, 1) for _ in range(3)]
            weight = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0])
            witness = box_change(vals, span, weight)
            self.assertEqual(witness is not None, grid(vals, span, weight), (vals, span, weight))
            if witness is not None:
                self.assertTrue(all(abs(x - v) <= e for x, v, e in zip(witness, vals, span)))
                self.assertNotEqual(fused_winner(vals, weight), fused_winner(witness, weight))

    def test_change_may_require_a_third_document(self):
        scores = [1.79507, 1.81304, 1.79392]
        self.assertEqual(fused_winner(scores), 0)
        self.assertIsNone(box_change(scores, [0, 0, 0.001]))
        example = box_change(scores, [0, 0, 0.002])
        self.assertEqual(tuple(map(float, example[:2])), tuple(scores[:2]))
        self.assertEqual(fused_winner(example), 1)
        r = radius(scores)
        self.assertAlmostEqual(float(r.distance), 0.000575)
        self.assertFalse(r.attained)
        self.assertTrue(r.protects(r.distance))

    def test_exact_ties_extremes_and_next_float(self):
        self.assertIsNone(radius([0, 2]).distance)
        self.assertFalse(radius([0, 0], 1).attained)
        self.assertTrue(radius([0, 1], 1).attained)
        self.assertEqual(radius([0, 1], 1).distance, Fraction(1, 2))
        for a in [0.0, 0.1, 1.0, 1e100, -1e100]:
            b = math.nextafter(a, math.inf)
            self.assertEqual(radius([b, a], 1).distance, (Fraction(b) - Fraction(a)) / 2)
            self.assertFalse(radius([b, a], 1).attained)
            self.assertTrue(radius([a, b], 1).attained)

    def test_interval_and_symmetric_predicates_agree(self):
        rng = random.Random(3245)
        for n in range(2, 11):
            for _ in range(25):
                scores = [rng.randint(-50, 50) / 10 for _ in range(n)]
                weight = rng.choice([0, 0.21, 0.5, 0.61, 1])
                result = radius(scores, weight)
                for e in (0, 0.005, 0.3, 3.0, result.distance or 0.0):
                    self.assertEqual(
                        result.protects(e), box_change(scores, [e] * n, weight) is None
                    )

    def test_reject_bad_data(self):
        for values in ([], [0] * 11, [float("nan")], [1, math.inf], [False, 0]):
            with self.assertRaises(ValueError):
                radius(values)
        for width in ([-1], [], [0, 0], [math.nan]):
            with self.assertRaises(ValueError):
                box_change([1], width)
        with self.assertRaises(ValueError):
            radius([0], -1.0)
        with self.assertRaises(ValueError):
            radius([0]).protects(-1)


if __name__ == "__main__":
    unittest.main()
