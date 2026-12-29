"""Test the fixed-width proof against independent exhaustive, dense and repeated solves."""

from itertools import product
import unittest

import numpy as np

from fieldlab import bounded, decision


def brute(values):
    n = len(values)
    weight = np.rint(np.asarray(values) * 1e6).astype(int)
    prefs = (1, 3, 4, 2, 0)

    def key(z):
        return (
            sum(int(weight[i, j]) for i, j in enumerate(z)),
            -sum((j - 2) ** 2 for j in z),
            tuple(prefs[j] for j in reversed(z)),
        )

    win = max((x for x in product(range(5), repeat=n) if sum(x) == 2 * n), key=key)
    return [2 + 2 * j for j in win]


class BoundedTest(unittest.TestCase):
    def test_tiny_against_brute_force(self):
        rng = np.random.default_rng(12)
        for n in (1, 2, 3, 4, 5, 6):
            for _ in range(5):
                x = rng.integers(-3, 4, (n, 5)) * 0.5e-6
                self.assertEqual(brute(x), bounded.exact(x))

    def test_prices_against_explicit_symbolic_numbers(self):
        # Use exact Python integers as a deliberately slow lexicographic embedding.
        # Candidate slopes scaled by 12 have secondary entries up to 48. Base 128 separates them.
        rng = np.random.default_rng(55)
        for n in (4, 7, 10, 17):
            for _ in range(6):
                w = rng.integers(-3, 4, (n, 5))
                prices, ties = bounded.thresholds(w)
                for i, row in enumerate(w):
                    key = [
                        int(v) * 128**n + int(bounded.PRIORITY[j]) * 128**i
                        for j, v in enumerate(row)
                    ]
                    slopes = [
                        max(
                            min((key[b] - key[a]) * 12 // (b - a) for a in range(k))
                            for b in range(k, 5)
                        )
                        for k in range(1, 5)
                    ]
                    self.assertEqual(
                        slopes,
                        [int(p) * 128**n + int(t) * 128**i for p, t in zip(prices[i], ties[i])],
                    )
                    self.assertEqual(slopes, sorted(slopes, reverse=True))
                base, gap = bounded.anchor(prices, ties)
                self.assertIn(gap, range(4))
                self.assertEqual(base.sum() + gap, 2 * n)

    def test_many_identical_rows_and_global_priority(self):
        for n in [4, 5, 8, 15, 80, 151]:
            for row in (
                [0, -5, -5, -5, 9],
                [5, 5, -7, 2, 5],
                [2, 0, 0, 2, 2],
                [1, 7, 1, 8, 2],
                [1, 1, 1, 1, 1],
            ):
                x = np.tile(row, (n, 1))
                self.assertEqual(bounded.exact(x), decision.exact(x))

    def test_repeated_samples_are_tied_by_new_position(self):
        rng = np.random.default_rng(5)
        for n in [2, 10, 50, 277]:
            for base in [rng.integers(-1, 2, (n, 5)) * 1e-6, rng.normal(size=(n, 5))]:
                solve = bounded.Bank(base)
                for _ in range(9):
                    choice = rng.integers(n, size=n)
                    y, log = solve.plan(choice)
                    self.assertEqual((2 + 2 * y).tolist(), decision.exact(base[choice]))
                    self.assertLessEqual(log["core"], 56)
        for bad in [[-1] * n, [1, 2], [n] * n, [0.0] * n]:
            with self.assertRaises((RuntimeError, ValueError, AssertionError)):
                solve.plan(bad)

    def test_all_residuals_and_extreme_rewards(self):
        rng = np.random.default_rng(2026)
        gaps = set()
        for _ in range(60):
            u = rng.normal(size=(24, 5))
            m = bounded.Bank(u)
            a, rec = m.plan()
            gaps.add(rec["gap"])
            self.assertEqual((a * 2 + 2).tolist(), decision.exact(u))
        self.assertEqual(gaps, {0, 1, 2, 3})
        for n in (1, 2, 3, 4):
            lim = (2**60 // n // (4 * n + 1) - 200) / 1e6
            x = rng.choice([-lim, lim], size=(n, 5))
            self.assertEqual(bounded.exact(x), decision.exact(x))

    def test_move_pruning_against_symbolic_ranking(self):
        rng = np.random.default_rng(2026)
        for n in (4, 15, 70, 126):
            x = rng.integers(-1, 2, (n, 5))
            base = rng.integers(5, size=n)
            keep = bounded.candidates(x, base)
            ref = set()
            for d in (-4, -3, -2, -1, 1, 2, 3, 4):

                def score(i):
                    a = base[i]
                    p = bounded.PRIORITY
                    return int(x[i, a + d] - x[i, a]) * 128**n + int(p[a + d] - p[a]) * 128**i

                rows = sorted(
                    (i for i in range(n) if 0 <= base[i] + d < 5), key=score, reverse=True
                )
                ref.update(rows[:7])
            self.assertEqual(keep.tolist(), sorted(ref))

    def test_fail_closed(self):
        for x in ([], [[1] * 3], [[1, 2, 3, 4, np.nan]], [[1e15] * 5] * 9):
            with self.assertRaises((AssertionError, ValueError, RuntimeError)):
                bounded.exact(x)


if __name__ == "__main__":
    unittest.main()
