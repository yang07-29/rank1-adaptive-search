"""Exhaustive small problems with ties, unequal prices, and impossible budgets."""

from fractions import Fraction
from itertools import product
from random import Random
from unittest import TestCase

from fieldlab.across import line, prepare, solve


def brute(scores, widths):
    cheap, mid, expensive = sorted(set(widths.values()))
    best = {}
    for ns in product(*(range(1, len(row) + 1) for row in scores.values())):
        pick = dict(zip(scores, ns, strict=True))
        used = sum(n * widths[k] for k, n in pick.items())
        profit = sum(Fraction(v) for k, n in pick.items() for v in scores[k][1:n])
        counts = [sum(pick[k] - 1 for k in pick if widths[k] == p) for p in (cheap, mid, expensive)]
        a, b, c = counts
        row = profit, -c, -b, a
        best[used] = max(row, best.get(used, row))
    return best


class BudgetAllocation(TestCase):
    def test_exhaustive_including_non_coprime_and_partial_prices(self):
        rng = Random(7254)
        for _ in range(38):
            prices = rng.sample(range(1, 16), 3)
            widths = {str(k): 3 * v for k, v in enumerate(prices + [rng.choice(prices)])}
            scores = {
                k: sorted(
                    [rng.randint(0, 5) * 0.125 for _ in range(rng.randint(2, 5))], reverse=True
                )
                for k in widths
            }
            best = brute(scores, widths)
            for budget in range(min(best), max(best) + 1, 3):
                if budget not in best:
                    with self.assertRaisesRegex(ValueError, "solution|Unreachable"):
                        solve(scores, widths, budget)
                    continue
                result = solve(scores, widths, budget, independent=True)
                self.assertEqual(budget, sum(r * widths[k] for k, r in result["ranks"].items()))
                exact = Fraction(int(result["energy_numerator"]), int(result["energy_denominator"]))
                a, b, c = result["added"]
                self.assertEqual((exact, -c, -b, a), best[budget])

    def test_no_added_direction(self):
        result = solve(
            {"x": [0], "y": [2], "z": [1]}, {"x": 1, "y": 3, "z": 4}, 8, independent=True
        )
        self.assertEqual(result["added"], [0, 0, 0])

    def test_flat_top_uses_earliest_cheapest_block(self):
        w = {"b": 2, "a": 2, "c": 3, "d": 4}
        x = {k: [1.0, 0, 0, 0] for k in w}
        out = solve(x, w, sum(w.values()) + 8, independent=True)
        self.assertEqual(out["ranks"], {"a": 4, "b": 2, "c": 1, "d": 1})
        self.assertEqual(out["added"], [4, 0, 0])

    def test_fractional_gain_can_change_choice_after_a_huge_common_term(self):
        # Rounding 2**60 + 1 before comparison would prefer the cheaper count on ties.
        scores = {"x": [2**60, 2**60, 0, 0], "y": [1, 1], "z": [0]}
        pick = solve(scores, {"x": 1, "y": 2, "z": 3}, 9, independent=True)
        self.assertEqual(pick["ranks"], {"x": 2, "y": 2, "z": 1})
        self.assertEqual(int(pick["energy_numerator"]), 2**60 + 1)

    def test_ratio_greedy_does_not_meet_exact_tie_or_objective(self):
        s = {"x": [7, 7], "y": [10, 10, 10], "z": [4, 4]}
        w = {"x": 2, "y": 3, "z": 4}
        # Taking 7/2 first leaves at most 4 + 7 with exact spend, rather than 10 + 10.
        self.assertEqual(solve(s, w, sum(w.values()) + 6)["added"], [0, 2, 0])

    def test_reject_missing_or_invalid_marginals(self):
        widths = {"x": 1, "y": 2, "z": 3}
        for bad in ([], [-1], [1, 2], [float("nan")], [float("inf")], [True]):
            with self.assertRaises(ValueError):
                prepare(dict(x=bad, y=[1], z=[1]), widths, 6)
        with self.assertRaises(ValueError):
            prepare({"x": [1]}, widths, 6)
        with self.assertRaises(ValueError):
            prepare({k: [1] for k in widths}, widths, 12)

    def test_roundoff_inversion_is_monotone(self):
        s = {"x": [1, 1.0 + 1e-14], "y": [1], "z": [1]}
        self.assertEqual(solve(s, {"x": 1, "y": 2, "z": 3}, 7)["energy_numerator"], "1")

    def test_unreachable_lines(self):
        self.assertIsNone(line([0, 10], [0, 9], 6, 9, 7))
        self.assertIsNone(line([0, 10], [0, 9], 6, 9, 24))
        self.assertEqual(line([0, 5, 7, 8], [0, 4, 8], 2, 3, 6), (8, 3, 0))
