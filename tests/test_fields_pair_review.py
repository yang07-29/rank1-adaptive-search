"""Small controlled examples for the CPU-only error decomposition."""

import itertools
import unittest

from fieldlab.pair_review import outcome, transition, measures


class Review(unittest.TestCase):
    def test_all_162_outcomes_and_swaps(self):
        for a, b, c, d in itertools.product((-1, 0, 1), repeat=4):
            for bit in (0, 1):
                state = outcome([a, b, c, d], bit)
                left = (a - b) * (-1) ** bit
                right = (d - c) * (-1) ** bit
                if not left * right:
                    self.assertEqual(state, "any_tie")
                elif min(left, right) > 0:
                    self.assertEqual(state, "both")
                elif max(left, right) < 0:
                    self.assertEqual(state, "neither")
                else:
                    self.assertEqual(state, "same_document")
                self.assertEqual(outcome((b, a, d, c), 1 - bit), state)
                self.assertEqual(outcome((c, d, a, b), 1 - bit), state)
                self.assertEqual(outcome((d, c, b, a), bit), state)

    def test_unequal_or_illegal_inputs(self):
        for v, b in (([0] * 4, 2), ([0] * 4, False), ([1] * 3, 0), ([1, 2, 3, float("inf")], 1)):
            with self.assertRaises(ValueError):
                outcome(v, b)
        with self.assertRaises(ValueError):
            transition([["both"]] * 3, [["both"]] * 2)
        with self.assertRaises(ValueError):
            transition([["unknown"]] * 3, [["both"]] * 3)

    def test_flip_and_reverse_can_cancel(self):
        b, n, t, s = "both", "neither", "any_tie", "same_document"
        a = [[b, n, t, s], [b, n, b, t], [b, n, s, s]]
        z = [[s, b, b, n], [n, b, n, t], [s, b, s, b]]
        d = transition(a, z)
        self.assertEqual(d["histogram"], [1, 0, 0, 1, 1, 0, 1])
        self.assertEqual((d["gains"], d["losses"]), (5, 4))
        self.assertAlmostEqual(d["delta"], 1 / 12)
        self.assertEqual(d["pooled"][0][3], 0)
        self.assertEqual(d["pooled"][3][0], 1)
        back = transition(z, a)
        self.assertEqual(back["histogram"], d["histogram"][::-1])
        self.assertEqual(back["delta"], -d["delta"])

    def test_tail_is_preserved_and_unretrieved_is_in_denominator(self):
        raw = {"nev": [[2, 1, 3, 4]], "rankings": [[5, 4, 3, 2, 1, 0]]}
        panels = {"g/q": {"before": list(range(20))}}
        states, ndcg = measures(raw, [0], panels, {"g": {"q": [5, 6, 88]}})
        self.assertEqual(states, ["both"])
        self.assertAlmostEqual(ndcg, (1 + 1 / 3) / (1 + 1 / 1.584962500721156 + 1 / 2))
        raw["rankings"][0][0] = 4
        with self.assertRaises(ValueError):
            measures(raw, [0], panels, {"g": {"q": [5]}})
