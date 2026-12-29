"""Analytic rank crossings. These artificial examples do not need the SCIDOCS judgments."""

from fractions import Fraction
import itertools
import random
import unittest

from fieldlab.weight_path import PathTrace, ordered, dot, verify_table, PIN, COLUMNS


class Paths(unittest.TestCase):
    def test_tie_is_not_a_neighborhood(self):
        s = PathTrace(["a", "z", "b"], [4.0, 3.0, 2.0], [2.0, 3.0, 4.0])
        self.assertEqual(list(s.events), [Fraction(1, 2)])
        self.assertEqual(len(s.events[Fraction(1, 2)]), 3)
        self.assertEqual(s.order(0), ["a", "z", "b"])
        self.assertEqual(s.order(0.5), ["z", "b", "a"])
        self.assertEqual(s.order(1), ["b", "z", "a"])
        self.assertEqual([s.order(x)[0] for x in s.steps(1)][:3], ["a", "z", "b"])
        self.assertEqual(s.mass(lambda order: order[0] == "z"), 0)

    def test_parallel_or_endpoint_tie(self):
        s = PathTrace(["a", "b", "c"], [0, 0, 2], [1, 1, 1])
        self.assertEqual(s.boundaries, [0, 1])
        self.assertEqual(len(s.events[1]), 2)
        self.assertEqual(s.order(0.75), ["c", "b", "a"])
        self.assertEqual(s.order(1), ["c", "b", "a"])
        p = PathTrace(["a", "b", "c"], [1, 1, 1], [3, 2, 1])
        self.assertEqual(p.order(0), ["c", "b", "a"])
        self.assertEqual(p.order(1), ["a", "b", "c"])
        self.assertEqual(p.mass(lambda rank: rank[0] == "a"), 1)

    def test_fractional_events_and_interval_constancy(self):
        rng = random.Random(44)
        for _ in range(24):
            ids = list("abcdef")
            a, b = ([rng.randrange(-4, 5) for _ in ids] for j in range(2))
            path = PathTrace(ids, a, b)
            for lft, rgt in itertools.pairwise(path.boundaries):
                points = [
                    lft + (rgt - lft) * f
                    for f in [Fraction(1, 100), Fraction(1, 2), Fraction(99, 100)]
                ]
                orders = [path.order(x) for x in points]
                self.assertEqual(orders[0], orders[1])
                self.assertEqual(orders[0], orders[2])
            self.assertEqual(path.order(0), ordered(ids, a))
            self.assertEqual(path.order(1), ordered(ids, b))
            self.assertAlmostEqual(path.mass(lambda _: 1), 1.0, places=14)
            for t, pairs in path.events.items():
                for left, right in pairs:
                    i, j = ids.index(left), ids.index(right)
                    self.assertEqual((1 - t) * a[i] + t * b[i], (1 - t) * a[j] + t * b[j])

    def test_schema_endpoint_validation(self):
        ids = list("abcdefghijklmnopqrst")
        by = [[i, 0, 0, 0, 0] for i in range(20)]
        rows = {
            "q": dict(
                called=ids[:10],
                orders={"rrf": ids},
                weights=dict(static=[-1.0, 0, 0], context=[1.0, 0, 0]),
                rankings=dict(static=ids, context=ids[::-1]),
            )
        }
        block = dict(predictions=PIN, columns=COLUMNS, rows={"q": by}, fixed=[0.1, 0.2])
        verify_table(rows, block)
        block["rows"]["q"][0][0] = 77
        with self.assertRaises(ValueError):
            verify_table(rows, block)
        self.assertEqual(dot([[1e16, 1, -1e16, 0, 0]], [1, 1, 1, 1, 1]), [1])

    def test_bounds_and_input(self):
        with self.assertRaises(ValueError):
            PathTrace(["a", "a"], [0, 1], [1, 0])
        p = PathTrace(["a", "b"], [1, 0], [0, 2])
        self.assertEqual(list(p.events), [Fraction(1, 3)])
        with self.assertRaises(ValueError):
            p.order(1.01)
        self.assertEqual(p.steps(2)[0], 0)
        with self.assertRaises(ValueError):
            p.steps(3)
