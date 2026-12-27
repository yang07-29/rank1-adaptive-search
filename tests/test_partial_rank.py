"""Independent finite-world checks for partial ranking. No judgments or PyTorch."""
from itertools import product
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import digest, load_scores, read_json
import partial_rank as pr
from run_partial import one

REPORTS = ROOT / "reports"


def enumerate_worlds(ids, visible, pmf):
    """Oracle for tiny pools: assign every unseen score and sort each joint outcome."""
    grid = np.linspace(0., 1., pmf.shape[1])
    atoms = [[(value, 1.)] if not math.isnan(value) else
             [(v, p) for v, p in zip(grid, row) if p] for value, row in zip(visible, pmf)]
    answer = np.zeros((2, len(ids)))
    for assignment in product(*atoms):
        scores, weights = zip(*assignment)
        mass = math.prod(weights)
        order = sorted(range(len(ids)), key=lambda i: (scores[i], ids[i]), reverse=True)
        for rank, i in enumerate(order, 1):
            answer[0, i] += mass / math.log2(rank+1)
            answer[1, i] += mass * scores[i]
    return answer


class ProductModelTest(unittest.TestCase):
    def test_random_worlds_with_ties_and_off_grid_observations(self):
        rng = np.random.default_rng(17)
        for n in (3, 4, 5):
            ids = ["10", "9", "09", "a", "a0"][:n]
            for width in (2, 3, 4, 6, 17):
                grid = np.linspace(0., 1., width)
                for k in (0, 1, n-1, n):
                    if width**(n-k) > 10000:
                        continue  # Bound the exponential oracle, not the method under test.
                    pmf = rng.dirichlet(np.ones(width), size=n)
                    p = np.full(n, np.nan)
                    p[rng.permutation(n)[:k]] = [grid[1], .314159265, .314159265, 0., 1.][:k]
                    with self.subTest(n=n, width=width, observed=k):
                        ref = enumerate_worlds(ids, p, pmf)
                        got = pr.expected_features(ids, p, pmf)
                        np.testing.assert_allclose(got, ref, rtol=0, atol=2e-12)
                        self.assertAlmostEqual(sum(got[0]), sum(1/math.log2(i+2) for i in range(n)))

    def test_point_masses_lexicographic_ties_and_adjacent_floats(self):
        ids = ["10", "9", "11", "2", "a"]
        pmf = np.tile([0., 1., 0.], (5, 1))
        p = np.array([.5, np.nan, np.nan, np.nextafter(.5, 1.), np.nextafter(.5, 0.)])
        rank, score = pr.expected_features(ids, p, pmf)
        order = [ids[i] for i in np.argsort(-rank)]
        self.assertEqual(order, ["2", "9", "11", "10", "a"])
        np.testing.assert_array_equal(score, np.where(np.isnan(p), .5, p))
        np.testing.assert_allclose((rank, score), enumerate_worlds(ids, p, pmf), atol=1e-15)

    def test_interpolation_conserves_probability_and_mean(self):
        values = np.r_[pr.GRID, np.random.default_rng(42).random(32)]
        y = pr.interpolate(values)
        np.testing.assert_array_equal(y[:len(pr.GRID)], np.eye(len(pr.GRID)))
        self.assertTrue((np.count_nonzero(y, axis=1) <= 2).all())
        np.testing.assert_allclose(y.sum(1), 1., atol=1e-15)
        np.testing.assert_allclose(y @ pr.GRID, values, rtol=0, atol=1e-15)
        for value in (-.01, 1.01, np.nan):
            with self.assertRaises(ValueError):
                pr.interpolate(value)

    def test_invalid_product_model(self):
        for ids, p, pmf in [(["a", "a"], [0., 1.], [[0., 1.]]*2),
                            (["a"], [np.inf], [[0., 1.]]), (["a"], [-.1], [[0., 1.]]),
                            (["a"], [np.nan], [[.1, .7]]), (["a"], [0.], [[-.1, 1.1]]),
                            (["a"], [0.], [[np.nan, 1.]]), (["a"], [0.], [[1.]])]:
            with self.assertRaises(ValueError):
                pr.expected_features(ids, p, pmf)


class StudentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        saved = REPORTS / "17-partial/student.json"
        info = read_json(saved.with_name("training.json"))
        if digest(saved) != info["model_sha256"]:
            raise ValueError("Changed student export")
        cls.nets = pr.decode(read_json(saved))
        cls.pos = read_json(REPORTS / "11-pairwise/fiqa/positions.json")
        cls.raw = read_json(REPORTS / "15-evidence/fiqa.json")
        cls.ids = list(cls.pos["6800"])
        cls.x = pr.inputs(cls.pos["6800"], cls.raw["6800"])
        models = read_json(REPORTS / "11-pairwise/model.json")
        cls.weights = models["full"]["weights"]
        cls.retrieval = models["retrieval_only"]["full"]["weights"]

    def test_zero_is_observed_and_not_missing(self):
        # Only the presence bit affects this one-unit network. A genuine zero
        # and an absent value must produce distinct, analytically known logits.
        net = {"item.weight": np.eye(1, 11, 9), "item.bias": np.zeros(1),
               "hidden.weight": np.array([[1., 0.]]), "hidden.bias": np.zeros(1),
               "out.weight": np.array([[1.], [0.]]), "out.bias": np.zeros(2)}
        v = np.array([0., np.nan])
        p = pr.posterior(np.zeros((2, 9)), v, [net])[0]
        self.assertAlmostEqual(p[0, 0], 1/(1+math.exp(-math.tanh(math.tanh(1.)))))
        np.testing.assert_array_equal(p[1], [.5, .5])
        obs = np.full(20, np.nan)
        absent = pr.posterior(self.x, obs, self.nets)
        obs[0] = 0.
        present = pr.posterior(self.x, obs, self.nets)
        self.assertGreater(np.max(abs(present[:, 1:] - absent[:, 1:])), 1e-8)

    def test_batch_and_document_permutations_preserve_identity(self):
        rng = np.random.default_rng(73)
        order = rng.permutation(20)
        x = np.stack((self.x, self.x*2))
        p = np.where(rng.random((2, 20)) < .5, rng.random((2, 20)), np.nan)
        ref = pr.posterior(x, p, self.nets)
        self.assertEqual(ref.shape, (3, 2, 20, 17))
        np.testing.assert_allclose(ref.sum(-1), 1., rtol=0, atol=1e-14)
        np.testing.assert_allclose(ref[:, 0], pr.posterior(x[0], p[0], self.nets), atol=1e-14)
        got = pr.posterior(x[::-1, order], p[::-1, order], self.nets)
        np.testing.assert_allclose(got, ref[:, ::-1, order], rtol=0, atol=1e-14)
        # Move the original RRF feature with its document; never recompute it from row position.
        ids = [self.ids[i] for i in order]
        admitted = pr.admission(self.ids, self.x, self.retrieval, 10)
        self.assertEqual(pr.admission(ids, self.x[order], self.retrieval, 10), admitted)
        old = pr.expected_features(self.ids, p[0], ref[:, 0].mean(0))
        new = pr.expected_features(ids, p[0, order], got[:, 1].mean(0))
        np.testing.assert_allclose(new, np.array(old)[:, order], rtol=0, atol=1e-13)
        self.assertEqual(pr.combine(ids, self.x[order], self.weights, new),
                         pr.combine(self.ids, self.x, self.weights, old))

    def test_callback_audits_unpaid_documents_and_mask(self):
        ids, x = self.ids, self.x
        for policy in ("head", "rrf"):
            for k in (0, 5, 10, 15, 20):
                chosen = pr.admission(ids, x, self.retrieval, k, policy)
                self.assertEqual(len(set(chosen)), k)
                cache = {d: i/20 for i, d in enumerate(chosen)}
                calls = []

                def lookup(d):
                    calls.append(d)
                    return cache[d]  # No unselected scores exist.

                before, v, preds = one(ids, x, chosen, lookup, self.nets, self.weights)
                self.assertEqual(calls, chosen)
                self.assertEqual({ids[i] for i in np.flatnonzero(np.isfinite(v))}, set(chosen))
                cache.update({d: -999 for d in ids if d not in chosen})
                calls.clear()
                after, changed, changed_preds = one(ids, x, chosen, lookup, self.nets, self.weights)
                self.assertEqual(calls, chosen)
                np.testing.assert_array_equal(changed, v)
                self.assertEqual(before, after)
                np.testing.assert_array_equal(preds, changed_preds)
                pmf = preds.mean(0)
                methods = ("mean", "integrate", "cascade") if k else ("mean", "integrate")
                for method in methods:
                    order = pr.partial_order(ids, x, chosen, v, pmf, self.weights, method)
                    self.assertCountEqual(order, ids)
                    if method == "integrate":
                        self.assertEqual(order, before)
                    if method == "cascade":
                        self.assertEqual(order[k:], [d for d in ids if d not in chosen])
                    bad = v.copy()
                    bad[0] = 0. if np.isnan(v[0]) else np.nan
                    with self.assertRaisesRegex(ValueError, "observation"):
                        pr.partial_order(ids, x, chosen, bad, pmf, self.weights, method)

    def test_all_observed_matches_every_archived_full_ranking(self):
        # Ranking artifacts only. No target relevance labels enter this comparison.
        scores = load_scores(REPORTS / "06-fiqa-rrf-bf16/scores.jsonl", self.pos)
        saved = read_json(REPORTS / "11-pairwise/fiqa/margins.json")
        self.assertEqual(len(saved), 648)
        # A deliberately wrong student prior must have zero effect when all scores are known.
        prior = np.zeros((20, 17))
        prior[:, 0] = 1.
        for q, margins in saved.items():
            ids = list(self.pos[q])
            x = pr.inputs(self.pos[q], self.raw[q])
            p = pr.observe(ids, ids, lambda d: scores[q][d][0])
            expected = sorted(margins, key=lambda d: (margins[d], d), reverse=True)
            for method in ("integrate", "mean", "cascade"):
                self.assertEqual(pr.partial_order(ids, x, ids, p, prior, self.weights, method), expected, q)


if __name__ == "__main__":
    unittest.main()
