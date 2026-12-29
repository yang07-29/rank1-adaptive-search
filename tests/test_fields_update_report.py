import unittest

import torch

from fieldlab.discrete_step import diagnose
from fieldlab.io import fingerprint
from fieldlab.update_report import audit_run, diagnostic


class StepHistory(unittest.TestCase):
    def setUp(self):
        theta = torch.ones(2)
        adam = theta + torch.tensor([torch.finfo(torch.float32).eps, 0.0])
        self.note = diagnose(theta, adam, torch.tensor([1.0, 4.0]), adam)

    def test_ledger_separates_continuous_and_stored(self):
        diagnostic(self.note, 2)
        self.assertEqual(self.note["projected"], 0)
        self.assertGreater(self.note["addition"], 0)
        for k, v in (("intended", 1), ("stored", 0), ("subtraction", 1e-9)):
            with self.assertRaises(ValueError):
                diagnostic({**self.note, k: v}, 2)
        self.note["shadow"]["changed"] = 0
        with self.assertRaises(ValueError):
            diagnostic(self.note, 2)

    def test_interior_without_correction(self):
        theta = torch.ones(2)
        adam = theta / 2
        record = diagnose(theta, adam, theta, adam)
        diagnostic(record, 2)
        record["shadow"]["extra"] = 1
        with self.assertRaises(ValueError):
            diagnostic(record, 2)

    def test_divergent_replay_does_not_explain_failed_position(self):
        rows = [
            dict(
                i=1,
                gradient_dot=1.0,
                adjusted_dot=1.0,
                g_norm=1.0,
                m_norm=4.1,
                before_clip=1.0,
                proposed_norm=1.19e-7,
                stored_norm=1.19e-7,
                proposal=self.note["proposal"],
                stored=self.note["stored"],
                cosine=0.2,
                correction_norm=0.0,
            )
        ]
        curve = fingerprint(rows)
        meta = dict(curve=curve, adapter="a", trainable=2)
        log = dict(
            original=curve,
            adapter="a",
            observed=curve,
            different=[],
            seconds=1,
            diagnostics=[self.note],
            tensors=dict(total=392, different=0),
        )

        def evaluate():
            return audit_run("step-42", log, meta, rows)

        good = evaluate()
        self.assertEqual(good["matched_violations"][0]["i"], 1)
        self.assertTrue(good["exact"])
        self.assertEqual(good["totals"]["crossed_on_write"], 1)
        log["tensors"]["different"] = 1
        self.assertFalse(evaluate()["exact"])
        self.assertEqual(evaluate()["matched_violations"], [])
        log["different"] = [1]
        with self.assertRaisesRegex(ValueError, "trajectory"):
            evaluate()
        log["observed"] = "b"
        self.assertEqual(evaluate()["first_different"], 1)
        self.assertEqual(evaluate()["matched_violations"], [])


if __name__ == "__main__":
    unittest.main()
