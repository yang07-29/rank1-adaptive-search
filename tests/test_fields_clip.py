from copy import deepcopy
import unittest

import numpy as np

from fieldlab.clip_trial import MATCH, check_pair, energy, singular_values


class ClipTests(unittest.TestCase):
    def test_thin_qr_against_full_matrix(self):
        rng = np.random.default_rng(87)
        for r, n, m in [(1, 7, 5), (4, 8, 10), (8, 31, 29), (3, 3, 3)]:
            a, b = rng.normal(size=(r, m)), rng.normal(size=(n, r))
            expected = np.linalg.svd(2 * b @ a, compute_uv=False)
            actual = singular_values(a, b, 2.0)
            np.testing.assert_allclose(actual, expected[:r], atol=1e-11)
            self.assertAlmostEqual(np.linalg.norm(2 * b @ a), energy(actual)["norm"])
            a[-1] = 0
            if r == 1:
                self.assertEqual(energy(singular_values(a, b, 2.0))["rank90"], 0)
            else:
                self.assertLess(energy(singular_values(a, b, 2.0))["rank90"], r)
        self.assertEqual(energy([3, 1, 0])["rank90"], 1)
        with self.assertRaises(ValueError):
            energy([1, 3, 2])
        with self.assertRaises(ValueError):
            singular_values(a, b, 0)

    def test_factor_isolation_and_schedule(self):
        base = {k: 0 for k in MATCH}
        base.update(steps=2, groups=40)
        c = {**base, "clip_norm": None}
        u = [
            dict(step=1, seen=32, learning_rate=0.0, loss=0.9, grad_norm=1.01),
            dict(step=2, seen=40, learning_rate=3e-5, loss=0.8, grad_norm=0.6),
        ]
        v = deepcopy(u)
        v[-1]["grad_norm"] = 2.0
        self.assertEqual(check_pair(base, c, u, v)["above_one"], [1, 2])
        for k in MATCH:
            with self.assertRaises(ValueError):
                check_pair(base, {**c, k: "altered"}, u, v)
        for field, new in [("learning_rate", 0.1), ("grad_norm", np.nan), ("seen", 32), ("step", 1)]:
            test = deepcopy(v)
            test[1][field] = new
            with self.assertRaises(ValueError):
                check_pair(base, c, u, test)

    def test_interaction_subtracts_two_within_seed_differences(self):
        from fieldlab.clip_report import interaction

        x = {}
        for j, seed in enumerate((42, 137, 2026)):
            x[f"masked-{seed}"] = {"on": np.array([0.32, j]), "off": np.array([0.32, j + 1])}
            x[f"point-{seed}"] = {"on": np.array([0.30, 2 * j]), "off": np.array([0.31, 2 * j])}
        d = interaction(x)
        np.testing.assert_allclose(d["interaction"], [-0.01, 1])
        np.testing.assert_allclose(d["loss_on"], [0.02, -1])
        np.testing.assert_allclose(d["loss_off"], [0.01, 0])
