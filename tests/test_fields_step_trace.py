import unittest

from fieldlab.step_trace import State, History, METRICS
from fieldlab.contrast_data import NAMES, SEEDS


def record(i):
    return dict(
        i=i,
        lr=1e-5,
        m_norm=2.0,
        proposed_norm=0.1,
        gradient_dot=-0.1,
        adjusted_dot=1e-9,
        proposal=0.02,
        stored=1e-7,
    )


class StepTrace(unittest.TestCase):
    def test_sign_threshold_and_old_failure_are_different_events(self):
        row = record(3)
        s = State("step", 42, 3, row)
        self.assertEqual(
            [s.event(k) for k in METRICS], [True, True, True, True, False, False, None]
        )
        row["stored"] = -0.001
        self.assertFalse(s.event("counted"))
        self.assertTrue(s.event("band"))
        row["proposal"] = -0.001
        self.assertFalse(s.event("band"))
        self.assertIsNone(State("grad", 42, 3, row).event("band"))

    def test_never_confuse_preliminary_storage_and_next_step(self):
        r = record(42)
        r["stored"] = 0.1
        r["guard"] = dict(dot=-1e-8, changed=812)
        s = State("guard", 137, 42, r)
        self.assertTrue(s.event("stored") and s.event("changed"))
        self.assertFalse(s.event("final") or s.event("band") or s.event("counted"))

    def test_cross_seed_wrap_and_empty_series(self):
        records = {k: [record(i + 1) for i in range(120)] for k in NAMES[1:]}
        for s in (42, 2026):
            for i in (118, 119, 120):
                records[f"step-{s}"][i - 1]["stored"] = 0.1
        h = History(records)
        self.assertEqual(len(h.rows), 15)
        self.assertEqual(h.counts("step", "band"), (6, 360, (3, 0, 3)))
        self.assertEqual(h.counts("step", "gradient"), (360, 360, (120, 120, 120)))
        self.assertIsNone(h.counts("grad", "band"))
        self.assertIsNone(h.counts("step", "changed"))
        self.assertEqual(sum(len(h.events("step", s, "band")) for s in SEEDS), 6)
        self.assertIsNone(h.next("grad", 42, "band", 5))
        self.assertIsNone(h.next("mean", 42, "changed", 42))
        self.assertEqual(h.next("step", 42, "band", 120), h.state("step", 2026, 118))
        self.assertEqual(h.next("step", 42, "band", 118, -1), h.state("step", 2026, 120))
        with self.assertRaises(ValueError):
            h.state("step", 42, 0)
        with self.assertRaises(ValueError):
            h.state("step", 42, True)
        with self.assertRaises(ValueError):
            h.events("step", 42, "unlisted")
        records["mean-42"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            History(records)


if __name__ == "__main__":
    unittest.main()
