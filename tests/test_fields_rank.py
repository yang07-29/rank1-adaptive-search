import itertools
import unittest

import numpy as np

from fieldlab.rank_math import MODES, make_plan, schedule, select_rows, split, stats


class PostTrainingTests(unittest.TestCase):
    def test_core_matches_full_output_and_frobenius_svd(self):
        rng = np.random.default_rng(175)
        for n in (3, 79):
            a, b = rng.normal(size=(8, 28)), rng.normal(size=(14, 8))
            x = rng.normal(size=(28, n))
            y = rng.normal(size=(28, 21))
            z, other = a @ x, a @ y
            f, diag = split(a, b, z @ z.T / n, other @ other.T / 21)
            for direction, inputs in (("response", x / np.sqrt(n)), ("weight", np.eye(28))):
                data = 2 * b @ a @ inputs
                s = np.linalg.svd(data, compute_uv=False)
                alpha, beta = f[direction]
                np.testing.assert_allclose(2 * beta @ alpha, 2 * b @ a, atol=1e-11)
                for k in (1, 4, 8):
                    left = 2 * (b @ a - beta[:, :k] @ alpha[:k])
                    self.assertAlmostEqual(
                        np.linalg.norm(left @ inputs) ** 2, float((s[k:] ** 2).sum()), places=7
                    )
                    self.assertAlmostEqual(
                        np.linalg.norm(left @ y) ** 2 / 21, sum(diag[direction]["check"][k:]), places=7
                    )
                    self.assertAlmostEqual(
                        np.linalg.norm(left) ** 2, sum(diag[direction]["weight"][k:]), places=7
                    )

    def test_heldout_independence_and_response_shift(self):
        rng = np.random.default_rng(19)
        all_rows = {}
        for i in range(9):
            a, b = rng.normal(size=(8, 16)), rng.normal(size=(11, 8))
            v = rng.normal(size=(8, 31))
            fit = v @ v.T
            f1, r1 = split(a, b, fit, np.eye(8))
            f2, r2 = split(a, b, fit, np.diag([100.0, 1.0, 3.0, 9.0, 1.0, 1.0, 2.0, 6.0]))
            self.assertNotEqual(r1["response"]["check"], r2["response"]["check"])
            for key in f1:
                for u, v in zip(f1[key], f2[key], strict=True):
                    np.testing.assert_array_equal(u, v)
            all_rows[f"layers.{i}.attn.q"] = r1
        results = {m: stats(all_rows, m, make_plan(all_rows, m)) for m in MODES}
        self.assertLessEqual(
            results["responsealloc"]["response_residual"], results["response"]["response_residual"]
        )
        self.assertLessEqual(
            results["weightalloc"]["weight_residual"], results["weight"]["weight_residual"]
        )
        self.assertLessEqual(
            results["response"]["response_residual"], results["weight"]["response_residual"]
        )

    def test_budget_matches_exhaustive_per_family_no_zero_ranks(self):
        rows = {
            "a.q": [8, 7, 4, 1],
            "b.q": [10, 4, 3, 3],
            "c.q": [2, 1, 1, 1],
            "d.v": [11, 1, 0, 0],
            "e.v": [3, 2, 2, 2],
        }
        picked = schedule(rows, 2)
        self.assertEqual(sum(picked.values()), 10)
        for family in ("q", "v"):
            a = [k for k in rows if k.endswith(family)]

            def value(vals):
                return sum(sum(rows[k][:i]) for k, i in zip(a, vals, strict=True))

            best = max(
                value(v) for v in itertools.product(range(1, 5), repeat=len(a)) if sum(v) == 2 * len(a)
            )
            self.assertEqual(value([picked[k] for k in a]), best)
        self.assertEqual(schedule(dict(reversed(list(rows.items()))), 2), picked)
        with self.assertRaises(ValueError):
            schedule({"a.q": [1, 4]}, 2)

    def test_calibration_excludes_diagnostic_rows(self):
        data = [dict(query=str(i), positive=["p"], negative=["n"]) for i in range(700)]
        records = select_rows(data)
        self.assertEqual(records, select_rows(data))
        self.assertEqual(len(set(q for q, _ in records)), 640)
        self.assertEqual(sum(d == "n" for q, d in records[:512]), 256)
        self.assertEqual(sum(d == "p" for q, d in records[512:]), 64)

    def test_recompute_seed_average_and_retention_without_labels_in_ordering(self):
        from fieldlab.rank_report import assess
        from fieldlab.rank_math import METHODS, SEEDS

        ids = list(map(str, range(20)))
        original = {s: [list(reversed(range(10)))] for s in SEEDS}
        new = {f"{m}-{s}": [list(reversed(range(10)))] for s in SEEDS for m in METHODS}
        new["responsealloc-42"] = [list(range(10))]
        means, contrasts, changed = assess([ids], [{"0": 1}], original, new)
        expected = (1 / np.log2(11) - 1) / 3
        self.assertAlmostEqual(contrasts["primary"][0], expected)
        self.assertAlmostEqual(contrasts["retention"][0], expected)
        self.assertEqual(changed["responsealloc-42"], 1)
        self.assertEqual(changed["responsealloc-137"], 0)
        self.assertAlmostEqual(means["responsealloc"], 1 + expected)
        with self.assertRaises(ValueError):
            assess([ids], [{"0": 1}], original, new, {k: "other" for k in new})
