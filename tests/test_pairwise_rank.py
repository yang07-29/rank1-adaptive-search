"""Test source-only pair construction, reproducible fold isolation and direct predictions."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pairwise_rank as pr


def fixture(n):
    data = {str(q): {"a": [1, 0, 0, 0, .85], "b": [0, 0, 0, 0, .1],
                     "c": [.25, 0, 0, 0, .4]} for q in range(n)}
    return data, {q: {"a": 1} for q in data}


class PairwiseTest(unittest.TestCase):
    def test_pairs_have_equal_query_mass_and_misses_are_not_negatives_only(self):
        data, labels = fixture(3)
        data["0"]["d"] = [0] * 5
        labels["2"] = {"outside": 1}
        x, mass, used = pr.design(data, labels, set(data))
        self.assertEqual((x.shape, used), ((5, 5), 2))
        self.assertAlmostEqual(mass[:3].sum(), .5)
        self.assertAlmostEqual(mass[3:].sum(), .5)
        self.assertEqual(len(pr.predict(data, pr.fit(data, labels, set(data)))), 3)
        with self.assertRaises(ValueError):
            pr.fit(data, labels, {"2"})

    def test_gradient_and_order(self):
        data, labels = fixture(3)
        model = pr.fit(data, labels, set(data))
        self.assertLess(model["objective"], math.log(2))
        self.assertLess(model["max_gradient"], 1e-9)
        self.assertEqual(model["weights"]["bge_discount"], 0)
        pred = pr.predict(data, model)["0"]
        self.assertGreater(pred["a"], pred["c"])
        self.assertGreater(pred["c"], pred["b"])
        with self.assertRaises(ValueError):
            pr.predict(data, {"weights": dict.fromkeys(pr.NAMES, np.nan)})

    def test_perturbing_a_held_out_label_cannot_change_its_prediction(self):
        data, labels = fixture(10)
        models, before = pr.crossfit(data, labels)
        held = [q for m in models for q in m["held_out"]]
        self.assertEqual(sorted(held), sorted(data))
        labels["0"] = {"b": 1}
        _, after = pr.crossfit(data, labels)
        self.assertEqual(before["0"], after["0"])
        self.assertTrue(any(before[q] != after[q] for q in data))

    def test_absence_and_ties(self):
        raw = {str(i): 1.0 for i in range(101)}
        self.assertEqual(pr.ranks(raw).get("100", 0), 0)
        self.assertEqual(pr.discount(0), 0)
        pos = {"q": {str(i): [i+1, 0] for i in range(20)}}
        cache = {"q": {d: (.5, 1, 0) for d in pos["q"]}}
        x = pr.features(pos, cache)["q"]
        self.assertEqual(x["0"][:3], [1, 0, 1])
        self.assertEqual(x["9"][3], 1)
        pos["q"]["0"] = [0, 0]
        with self.assertRaises(ValueError):
            pr.features(pos, cache)
        with self.assertRaises(ValueError):
            pr.features({}, cache)

    def test_retrieval_control_is_invariant_to_model_features(self):
        data, labels = fixture(3)
        clean = pr.retrieval_only(data)
        data["0"]["a"][-2:] = [.01, 0]
        self.assertEqual(clean, pr.retrieval_only(data))
        weights = pr.fit(clean, labels, set(clean))["weights"]
        self.assertEqual([weights[k] for k in pr.NAMES[-2:]], [0, 0])
