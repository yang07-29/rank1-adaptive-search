"""Re-solving a resampled budget is not the same as copying fixed decisions."""

import unittest
import numpy as np

from fieldlab import decision, batch_redraw, redraw_report, statistics_ir


class RedrawTest(unittest.TestCase):
    def setUp(self):
        self.data, self.payoff = {}, {}
        rng = np.random.default_rng(5523)
        for g, n in (("a", 7), ("b", 17)):
            values = rng.normal(size=(n, 5))
            depth = decision.exact(values)
            self.data[g] = {
                str(i).zfill(2): dict(counts={"decision_dp": d}, values={"decision": v.tolist()})
                for i, (d, v) in enumerate(zip(depth, values))
            }
            self.payoff[g] = rng.random((n, 5))

    def test_same_draws_as_original_interval_and_dense_resolve(self):
        reps = 269
        blind = batch_redraw.analyze(self.data, reps)
        actual = redraw_report.compare(self.data, self.payoff, blind)
        blocks = []
        focus = np.zeros(reps)
        rng = np.random.default_rng(42)
        for g, d in self.data.items():
            values, old = batch_redraw.evidence(d)
            n = len(d)
            y = self.payoff[g]
            blocks.append((y[np.arange(n), old] - y[:, 2])[:, None])
            for i in range(reps):
                sample = np.sort(rng.integers(n, size=n))
                fresh = np.asarray(decision.exact(values[sample])) // 2 - 1
                focus[i] += (y[sample, fresh] - y[sample, 2]).mean() / len(self.data)
        expected = statistics_ir.grouped_bootstrap(blocks, reps=reps, seed=42)
        np.testing.assert_allclose(expected[0], actual["copied"]["interval"], rtol=0, atol=1e-13)
        np.testing.assert_allclose(
            np.quantile(focus, [0.025, 0.975]),
            actual["reallocated"]["interval"],
            rtol=0,
            atol=1e-13,
        )
        self.assertGreater(blind["groups"]["a"]["fixed_over"], 0)
        self.assertGreater(blind["groups"]["b"]["fixed_under"], 0)

    def test_flat_response(self):
        blind = batch_redraw.analyze(self.data, 8)
        for item in self.payoff.values():
            item.fill(0.2)
        result = redraw_report.compare(self.data, self.payoff, blind)
        self.assertEqual(result["reallocated"]["interval"], [0.0, 0.0])
        self.assertEqual(result["copied"]["interval"], [0.0, 0.0])

    def test_guard_redrawn_decisions(self):
        blind = batch_redraw.analyze(self.data, 10)
        blind["groups"]["b"]["actions_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "actions differ"):
            redraw_report.compare(self.data, self.payoff, blind)

    def test_fail_on_accidental_permutation(self):
        self.data["a"] = dict(reversed(list(self.data["a"].items())))
        with self.assertRaisesRegex(ValueError, "Tie order"):
            batch_redraw.analyze(self.data, 20)


if __name__ == "__main__":
    unittest.main()
