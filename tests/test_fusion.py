"""Small contracts for the fixed-ten ablation and the serving path."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
from evaluate import read_json
from fusion import feedback, rank_ten, reweight
from live_search import bundle, gate, search
from pairwise_rank import NAMES
from partial_rank import inputs, observe
from run_fusion import POLICIES, checked_rows, plan_for, ten_scores
from train_fusion import objective

REPORTS = BASE / "reports"


class FusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = bundle(REPORTS)
        cls.gate = gate(REPORTS)
        cls.q = "10039"
        cls.pos = read_json(REPORTS/"11-pairwise/fiqa/positions.json")[cls.q]
        cls.ev = read_json(REPORTS/"15-evidence/fiqa.json")[cls.q]
        cls.x = inputs(cls.pos, cls.ev)
        cls.plan = plan_for(REPORTS)
        cls.ids = list(cls.pos)
        cls.called = cls.plan[cls.q]["head"][:10]
        cls.scores = ten_scores(REPORTS, cls.plan, None)[0][cls.q]
        cls.visible = observe(cls.ids, cls.called, cls.scores.__getitem__)

    def test_vote_direction_smoothing_and_unobserved(self):
        w = np.ones(3)
        x = np.array([[1., .1, .8], [.1, .9, .1], [.4, .7, .2]])
        v = np.array([.2, .8, np.nan])
        self.assertAlmostEqual(feedback(x, v, w), 2.6/4.6)
        self.assertAlmostEqual(feedback(x, v[[1, 0, 2]], w), 2/4.6)
        self.assertEqual(feedback(x, v, np.array([0., 1., 0.])), .5)

    def test_mass_and_model_features(self):
        w = self.models[0]
        for name in POLICIES:
            new = reweight(name, w, self.x, self.visible, self.gate)
            self.assertAlmostEqual(sum(w.values()), sum(new.values()), places=12)
            for k in NAMES[3:]:
                self.assertEqual(new[k], w[k])
            for k in NAMES[:3]:
                self.assertGreaterEqual(new[k], 0)
        new = reweight("anchor", w, self.x, self.visible)
        for i in [0, 2]:
            self.assertEqual(new[NAMES[i]], .5*w[NAMES[i]])

    def test_reject_bad_calls(self):
        for obs in [{}, {**self.scores, "out": .4}, {**self.scores, self.called[1]: np.nan}]:
            with self.assertRaises(ValueError):
                rank_ten(self.ids, self.x, self.called, obs, self.models[0], self.models[2])
        with self.assertRaises(ValueError):
            reweight("unknown", self.models[0], self.x, self.visible)
        for name, k in (("anchor", 11), ("context", 10)):
            with self.assertRaises(ValueError):
                search("query", k, None, None, None, self.models, fusion=name)

    def test_serving_entry_matches_frozen_orders(self):
        folder = REPORTS/"23-fusion/archive"
        _, rows = checked_rows(REPORTS, folder, read_json(folder/"frozen.json")["predictions_sha256"])
        for name in POLICIES:
            index, classifier = Mock(), Mock()
            index.retrieve.return_value = self.pos, self.ev
            classifier.return_value = self.scores
            result = search("query", 10, index, self.pos, classifier, self.models,
                            fusion=name, fitted=self.gate)
            self.assertEqual(classifier.call_count, 1)
            self.assertEqual(list(classifier.call_args.args[1]), self.called)
            self.assertEqual([r["docid"] for r in result["results"]], rows[self.q]["order"][name])
            by_old = sorted(result["results"], key=lambda r: r["original"])
            self.assertEqual([r["docid"] for r in by_old], rows[self.q]["order"]["original"])

    def test_gate_gradient_matches_central_difference(self):
        rng = np.random.default_rng(9)
        z = rng.standard_normal((2, 9))
        z[:, 0] = 1
        theta = rng.standard_normal((9, 3))*.3
        data = (rng.uniform(-1, 1, (3, 3)), np.array([0, 0, 1]), np.array([.25, .25, .5]))
        args = (z, data, np.array([1., 1.2, .9]), .01)
        _, grad = objective(theta, *args)
        for i in np.ndindex(theta.shape):
            h = np.zeros_like(theta)
            h[i] = 1e-5
            finite = (objective(theta+h, *args)[0]-objective(theta-h, *args)[0])/2e-5
            self.assertAlmostEqual(grad[i], finite, places=8)


if __name__ == "__main__":
    unittest.main()
