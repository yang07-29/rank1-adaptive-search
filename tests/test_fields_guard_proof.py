import copy
import unittest

import numpy as np

from fieldlab.guard_proof import NAMES, audit_write, paired_outputs, passed, trajectory
from fieldlab.guard_report import compare, improved


def row(i):
    return dict(
        i=i,
        lr=0.01,
        seen=i * 16,
        task=dict(loss=0.4, slots=12, tokens=11),
        replay=dict(loss=0.2, slots=8, tokens=7),
        gradient_dot=-1.0,
        adjusted_dot=-1.0,
        g_norm=1.0,
        m_norm=2.0,
        cosine=-0.5,
        before_clip=1.0,
        proposed_norm=1.0,
        stored_norm=0.3,
        proposal=2.0,
        stored=0.0003,
        correction_norm=0.2,
        guard=dict(
            mode="search",
            scale=0.501,
            dot=-1e-7,
            extra=18,
            changed=2,
            distance=0.001,
            norm=0.301,
            moved=True,
        ),
    )


class GuardHistory(unittest.TestCase):
    def test_common_history_and_first_divergence(self):
        rows = [row(1), row(2)]
        reference = [{k: v for k, v in r.items() if k != "guard"} for r in rows]
        reference[1]["proposal"] = 1.9
        s = trajectory(rows, reference, 100)
        self.assertEqual([s["first_guard"], s["first_preliminary_difference"]], [1, 2])
        self.assertEqual([s["before_absolute"], s["after_absolute"], s["attempts"]], [2, 0, 36])
        self.assertTrue(passed({n: s for n in NAMES}))
        reference[0]["proposal"] = 1.8
        s = trajectory(rows, reference, 100)
        self.assertFalse(passed({n: s for n in NAMES}))
        self.assertFalse(passed({}))

    def test_interior_steps_are_excluded_from_projection_residuals(self):
        r = row(1)
        r.update(proposal=-1.0, stored=-1.0, correction_norm=0.0, stored_norm=1.0)
        r["guard"].update(mode="adam", norm=1.0, dot=-1.0, scale=0, changed=0, distance=0, extra=0)
        self.assertEqual(audit_write(r, 2), (False, False))

    def test_negative_dot_is_feasible_even_outside_the_absolute_band(self):
        r = row(1)
        r["guard"]["dot"] = -0.004
        self.assertEqual(audit_write(r, 4), (True, True))
        r["guard"]["dot"] = 1e-50
        with self.assertRaisesRegex(ValueError, "readback"):
            audit_write(r, 4)

    def test_bad_ledgers_and_tampered_replay(self):
        for field, value in (
            ("dot", 1e-18),
            ("extra", 35),
            ("scale", 0.49),
            ("changed", 10),
            ("distance", 0),
            ("mode", "projection"),
            ("moved", False),
        ):
            r = row(1)
            r["guard"][field] = value
            with self.assertRaises(ValueError):
                audit_write(r, 5)
        r = row(1)
        a = copy.deepcopy(r)
        a["replay"]["tokens"] += 1
        with self.assertRaisesRegex(ValueError, "bill"):
            trajectory([r], [a], 4)

    def test_fallback_fails_acceptance_even_with_zero_violations(self):
        r = row(1)
        r["guard"].update(mode="fallback", moved=False, scale=None, dot=0, norm=0)
        s = trajectory(
            [r, row(2)], [{k: v for k, v in row(i).items() if k != "guard"} for i in (1, 2)], 4
        )
        self.assertEqual(s["fallback"], 1)
        self.assertFalse(passed({k: s for k in NAMES}))

    def test_scoring_bill_identity_and_order_are_checked(self):
        pin = dict(sources={}, inputs={})
        price = dict(tokens=4, slots=8, batches=1, pairs=1, seconds=1)
        output = dict(
            identity=dict(sources={}, tokens={}, adapter="a"),
            bill=dict(new=price, old=price),
            rankings=[list(range(6))],
            forum=[[6, 5, 4, 3, 2, 1]],
            nev=[[0, 1, 2, 3]],
        )
        other = copy.deepcopy(output)
        paired_outputs(output, other, "a", pin)
        other["bill"]["old"]["slots"] += 1
        with self.assertRaisesRegex(ValueError, "bill"):
            paired_outputs(output, other, "a", pin)
        output["rankings"][0].reverse()
        with self.assertRaisesRegex(ValueError, "ranking"):
            paired_outputs(output, output, "a", pin)

    def test_average_seeds_before_resampling_and_communities_after(self):
        a = np.array([[1, -1, 0], [-1, 0, 1], [0, 1, -1], [1, 0, -1]])
        b = np.array([[1] * 3, [0] * 3, [0] * 3, [0] * 3])
        result = compare(a, b, [0, 0, 1, 2], ["x", "y", "y", "y"], reps=101)
        self.assertEqual(result["mean"]["paired_interval"], [0.0, 0.0])
        self.assertEqual(result["mean"]["forum_interval"], [0.5, 0.5])
        self.assertFalse(improved(result["mean"]))
        self.assertTrue(improved(dict(paired_interval=[0.0001, 0.1], forum_interval=[0.01, 0.05])))
        self.assertFalse(improved(dict(paired_interval=[0.01, 0.1], forum_interval=[0, 0.1])))


if __name__ == "__main__":
    unittest.main()
