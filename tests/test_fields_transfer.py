"""Toy keyed inputs exercise post-commit recovery and the strict two-gate rule."""

import itertools
import random
from unittest import TestCase
import numpy as np

from fieldlab import contrast_data as data
from fieldlab.contrast_proof import curve_audit, recompute
from fieldlab.contrast_report import compare, decision, paired_metrics, restore, trajectory
from fieldlab.io import fingerprint
from fieldlab.policy import mix


class PairedReport(TestCase):
    def test_anonymization_recovers_independent_permutations(self):
        test = [
            (["q" + str(i), "r" + str(i)], ["hot" + str(i), "cold" + str(i)]) for i in range(80)
        ]
        unkeyed = [data.ordered(p) for p in test]
        scores = [
            [
                float(q[1:] == d[3:] if q[0] == "q" else q[1:] == d[4:])
                for q in questions
                for d in docs
            ]
            for questions, docs in unkeyed
        ]
        masked = restore(test, [], fingerprint(unkeyed))
        self.assertEqual(set(masked["mapping"]), {0, 1})
        self.assertTrue(np.all(paired_metrics(scores, masked["mapping"])["both"] == 1))
        with self.assertRaisesRegex(ValueError, "different inputs"):
            restore(test[::-1], [], fingerprint(unkeyed))

    def test_transitive_shared_text_and_contamination(self):
        test = [
            (["Q", "w"], ["d", "m"]),
            (["a", "c"], [" x ", "Ｍ"]),
            (["G", "p"], ["x", "z"]),
            (["s", "t"], ["f", "r"]),
        ]
        trained = [([" q  ", "k"], ["Ｒ", "Z"])]
        labels = restore(test, trained, fingerprint([data.ordered(r) for r in test]))
        self.assertEqual(labels["overlap"], [1, 0, 2, 2])
        self.assertEqual(len(set(labels["clusters"])), 2)
        self.assertEqual(labels["clusters"][0], labels["clusters"][2])

    def test_tie_same_and_inverted(self):
        a = paired_metrics([[2, 1, 3, 4], [2, 1, 4, 3], [1, 2, 4, 3], [1, 1, 3, 4]], [0] * 4)
        for i, name in enumerate(["both", "same_document", "neither", "any_tie"]):
            np.testing.assert_array_equal(a[name], np.eye(4)[i])
        np.testing.assert_array_equal(a["single"], [1, 0.5, 0, 0.5])
        np.testing.assert_allclose(a["mean_signal"] - a["mean_abs_bias"], a["worst_margin"])
        with self.assertRaises(ValueError):
            paired_metrics([[2, 1, 3, 4]], [2])

    def test_community_weight_and_cluster_oracle(self):
        values = {k: dict(both=np.zeros(3), forum=np.zeros(4)) for k in ["parent", *data.STUDIES]}
        values["step"] = dict(both=np.array([0, 1, 0]), forum=np.array([0, 0, 0, 1]))
        result = compare(values, [0, 0, 1], ["a", "a", "a", "b"], reps=400)["primary"]
        self.assertAlmostEqual(result["paired_delta"], 1 / 3)
        self.assertAlmostEqual(result["forum_delta"], 0.5)
        self.assertEqual(result["paired_interval"], [0.0, 0.5])
        self.assertEqual(result["forum_interval"], [0.5, 0.5])
        self.assertTrue(decision(result))
        result["paired_interval"][0] = -0.01
        self.assertFalse(decision(result))
        result["paired_interval"][0] = -0.0099
        result["forum_interval"][0] = 0
        self.assertFalse(decision(result))

    def test_six_slot_fusion_including_ties(self):
        ids = list(range(20))
        for values in itertools.permutations(range(6)):
            self.assertEqual(recompute(values), mix(ids, values, 0.5)[:6])
        rng = random.Random(10)
        for _ in range(120):
            v = [rng.randrange(3) for _ in range(6)]
            self.assertEqual(recompute(v), mix(ids, v, 0.5)[:6])

    def test_detect_optimizer_drift(self):
        c = dict(
            g_norm=1.0,
            m_norm=1.0,
            cosine=0.2,
            gradient_dot=0.2,
            adjusted_dot=0.2,
            before_clip=1.0,
            proposed_norm=0.2,
            stored_norm=0.1,
            correction_norm=0.1,
            proposal=0.1,
            stored=0.00000001,
            seen=16,
            task=dict(tokens=30, loss=0.1),
            replay=dict(tokens=12),
        )
        curve_audit(c, "step")
        d = trajectory([c])
        self.assertEqual((d["feasible_grad_but_up"], d["stored_up"]), (1, 0))
        with self.assertRaisesRegex(ValueError, "constraint"):
            curve_audit({**c, "stored": 0.09}, "step")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            curve_audit(c, "grad")
