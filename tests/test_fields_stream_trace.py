"""Certify integer sensitivity at a fixed Bellman state, independent of new task labels."""

from itertools import product
from random import Random
from unittest import TestCase

from fieldlab.stream import admissible, train, SCALE
from fieldlab.stream_trace import explain, minimum_change


def exhaustive(tariff, reward, left, credit, radius):
    """Compare all coordinate choices, including changes contrary to the helpful sign."""
    best = {}
    for change in product(range(-radius, radius + 1), repeat=4):
        vector = tuple(a + b for a, b in zip(reward, (0, *change), strict=True))
        j, _ = tariff.select(vector, left, credit, "bellman")
        cost = max(map(abs, change))
        best[j] = min(best.get(j, cost), cost)
    return best


class StreamTraceTest(TestCase):
    def test_exhaustive_corners_and_unfavorable_ties(self):
        rng = Random(701)
        table = train([[0, 2 / SCALE, 1 / SCALE, 0, 1 / SCALE], [0, 0, 0, 1 / SCALE, 0]])
        for _ in range(16):
            left = rng.choice([2, 3, 4, 5])
            balance = rng.randrange(5)
            vector = (0,) + tuple(rng.randint(-1, 1) for _ in range(4))
            brute = exhaustive(table, vector, left, balance, 3)
            for j, _ in admissible(left, balance):
                got = minimum_change(table, vector, left, balance, j)
                if got <= 3:
                    self.assertEqual(brute[j], got)
                else:
                    self.assertNotIn(j, brute)

    def test_first_max_is_not_lowest_depth(self):
        tariff = train([[0] * 5])
        vector = (0, 0, 0, 0, 0)
        self.assertEqual(minimum_change(tariff, vector, 3, 0, 2), 0)
        self.assertEqual(minimum_change(tariff, vector, 3, 0, 1), 1)
        self.assertEqual(minimum_change(tariff, vector, 3, 0, 0), 1)
        self.assertEqual(minimum_change(tariff, (0, 0, 2, 0, 0), 3, 0, 0), 3)

    def test_tie_displacement_and_strict_integers(self):
        tariff = train([[0] * 5])
        self.assertEqual(minimum_change(tariff, (0, 1, 3, 0, 0), 2, 0, 1), 2)
        self.assertEqual(minimum_change(tariff, (0, 3, 1, 0, 0), 2, 0, 2), 1)
        with self.assertRaises(ValueError):
            minimum_change(tariff, (1, 0, 0, 0, 0), 2, 0, 2)
        with self.assertRaises(ValueError):
            minimum_change(tariff, (0, 1.5, 0, 0, 0), 2, 0, 2)
        with self.assertRaises(ValueError):
            minimum_change(tariff, (0, 0, 0, 0, 0), 2, 0, 4)

    def test_last_change_is_only_required_by_budget(self):
        tariff = train([[0] * 5])
        rows = explain(tariff, [[0] * 5] * 2, [6, 6], [2, 10])
        self.assertEqual([r["min_units"] for r in rows], [1, 0])
        self.assertEqual([r["actual_balance"] for r in rows], [0, 4])
        self.assertEqual([r["given_live_balance"] for r in rows], [6, 10])
        with self.assertRaisesRegex(ValueError, "settle"):
            explain(tariff, [[0] * 5] * 2, [6, 6], [2, 6])
        with self.assertRaisesRegex(ValueError, "cached trajectory"):
            explain(tariff, [[0] * 5] * 2, [2, 10], [6, 6])
