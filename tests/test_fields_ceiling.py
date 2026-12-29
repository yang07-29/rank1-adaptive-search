"""Exhaust all reader orders independently of the positive-prefix argument."""

from copy import deepcopy
from fractions import Fraction
from itertools import permutations
from math import factorial, log2
from unittest import TestCase

from fieldlab.fusion_ceiling import DEPTHS, check, dcg, fused, load, permutation, positions, table
from fieldlab.policy import mix
from fieldlab.ceiling_report import COLUMNS, explain, aggregate
from fieldlab.ceiling_verify import direct


def production(order):
    ids = list(range(len(order)))
    margins = [-order.index(i) for i in ids]
    return mix(ids, margins, 0.5)


def exhaustive(n):
    rewards = [Fraction(1 / log2(i + 2)) for i in range(n)]
    sums = [sum(v for i, v in enumerate(rewards) if label >> i & 1) for label in range(1 << n)]
    winners = [-1] * (1 << n)
    for order in permutations(range(n)):
        ranked = production(order)
        for mask in range(1 << n):
            result = sum((mask >> key & 1) << i for i, key in enumerate(ranked))
            winners[mask] = max(winners[mask], sums[result])
    return winners


class FusionCatalogue(TestCase):
    def test_every_small_order_including_negatives_ahead(self):
        for n in range(1, 7):
            expected = exhaustive(n)
            rows = table(n, chunk=17)
            self.assertEqual([dcg(a) for a, _ in rows], expected)
            self.assertEqual(rows, table(n, chunk=113))

    def test_every_witness_against_production_ranker(self):
        matrices = load()
        for n in DEPTHS:
            for mask, (target, order) in enumerate(matrices[str(n)]):
                result = production(order)
                self.assertEqual(result, fused(order))
                self.assertEqual(positions(result, mask), target)
                if n < 10:
                    extension = order + list(range(n, n + 2))
                    self.assertEqual(production(extension), result + [n, n + 1])

    def test_winning_ties_uses_front_order(self):
        for n in DEPTHS:
            rows = load()[str(n)]
            self.assertEqual(rows[1][0], 1)
            self.assertEqual(rows[1 << (n - 1)][0], 2)
            self.assertTrue(all(rows[1 << i][0] == 1 for i in range(n - 1)))
        self.assertEqual(fused([1, 0]), [0, 1])

    def test_general_oracle_detects_feasible_but_suboptimal_order(self):
        original = load()["4"]
        self.assertEqual(direct(4, original, block=3), 8)
        rows = deepcopy(original)
        # An unverified identity order is feasible, but not globally optimal.
        rows[4] = [4, [0, 1, 2, 3]]
        with self.assertRaisesRegex(ValueError, "maximum"):
            direct(4, rows)

    def test_loss_accounting_includes_the_unobserved_suffix_and_missing_positives(self):
        front = list(range(20))
        book = load()
        cases = []
        for truth in [{77}, {10}, {9}, {0}, {1, 7, 12, 30}, {1, 3, 5, 8, 9, 10, 45}]:
            seen = []
            for n in (6, 10):
                row, _ = explain(front, front, truth, n, book)
                self.assertAlmostEqual(sum(row[k] for k in COLUMNS), 1)
                self.assertTrue(all(row[k] >= 0 for k in COLUMNS))
                if truth == {77}:
                    self.assertEqual(row["outside20"], 1)
                if truth == {10}:
                    self.assertEqual(row["entry10"], 1)
                if truth == {9}:
                    if n == 6:
                        self.assertAlmostEqual(row["unread"], 1 - 1 / log2(11))
                    else:
                        self.assertAlmostEqual(row["fusion"], 1 - 1 / log2(3))
                seen.append(row["best"])
                cases.append(row)
            self.assertLessEqual(*seen)
        self.assertEqual(aggregate(cases)["n"], 12)

    def test_reject_cross_boundary_reader_swap(self):
        order = list(range(20))
        swapped = order.copy()
        swapped[5], swapped[6] = swapped[6], swapped[5]
        with self.assertRaisesRegex(ValueError, "unobserved"):
            explain(order, swapped, {5}, 6, load())

    def test_order_between_two_negatives_changes_the_best_positive(self):
        # Both readers place the only positive first.
        self.assertEqual(production([1, 0, 2, 3]), [0, 1, 2, 3])
        self.assertEqual(production([1, 2, 0, 3]), [1, 0, 2, 3])
        self.assertEqual(load()["4"][2], [1, [1, 2, 0, 3]])

    def test_lexicographic_serial_number(self):
        for n in range(1, 7):
            for i, p in enumerate(permutations(range(n))):
                self.assertEqual(permutation(n, i), list(p))
            with self.assertRaises(ValueError):
                permutation(n, factorial(n))

    def test_duplicate_or_unachievable_witnesses_are_rejected(self):
        rows = deepcopy(load()["4"])
        rows[8][0] = 1
        with self.assertRaises(ValueError):
            check(4, rows)
        rows[8] = [2, [3, 3, 1, 0]]
        with self.assertRaises(ValueError):
            check(4, rows)
        with self.assertRaises(ValueError):
            check(4, rows[:-1])
        with self.assertRaises(ValueError):
            table(11)


if __name__ == "__main__":
    import unittest

    unittest.main()
