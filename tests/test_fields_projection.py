"""A failed numerical property must survive archiving and remain a strict-test failure."""

import math
import unittest

from fieldlab.contrast_proof import ProjectionResidual, projection_report, verify_receipt
from fieldlab.io import fingerprint


def trial(**changes):
    return {
        "i": 118,
        "g_norm": 1.0,
        "m_norm": 2.0,
        "gradient_dot": 0.0,
        "adjusted_dot": 0.0,
        "before_clip": 1.0,
        "proposed_norm": 1.0e-5,
        "stored_norm": 9.9e-6,
        "correction_norm": 1.0e-6,
        "proposal": 2.0e-6,
        "stored": 2.1e-8,
        "cosine": 0.0,
        **changes,
    }


class ResidualTest(unittest.TestCase):
    def test_counts_both_signs_and_keeps_the_boundary(self):
        curves = {"step-42": [trial(stored=1.0e-8), trial(i=119), trial(i=120, stored=-1.5e-8)]}
        check = projection_report(curves)
        self.assertEqual(check["checked"], 3)
        self.assertFalse(check["strict_ok"])
        self.assertEqual(check["failed_steps"], 2)
        self.assertEqual([r["i"] for r in check["failures"]["step-42"]], [119, 120])
        with self.assertRaises(ProjectionResidual):
            projection_report(curves, strict=True)
        self.assertTrue(projection_report({"step-42": [trial(stored=0)]}, strict=True)["strict_ok"])

    def test_nan_wrong_arm_and_negative_norm_are_never_record_only(self):
        for row in (
            trial(proposal=math.inf),
            trial(m_norm=-4),
            trial(stored=math.nan),
            trial(m_norm=0),
        ):
            with self.assertRaises(ValueError):
                projection_report({"step-42": [row]})
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            projection_report({"mean-42": [trial()]})

    def test_preinference_receipt_catches_substitution(self):
        table = {"step-42": [trial()]}
        meta = {"step-42": dict(adapter="abc", seed=42)}
        chk = projection_report(table)
        row = dict(
            adapter="abc",
            runs=fingerprint(meta["step-42"]),
            curve=fingerprint(table["step-42"]),
            checked=1,
            failures=chk["failures"]["step-42"],
        )
        receipt = dict(strict_ok=False, models={"step-42": row})
        verify_receipt(chk, meta, table, receipt)
        for key, value in (
            ("adapter", "def"),
            ("curve", "wrong"),
            ("checked", 2),
            ("failures", []),
        ):
            other = dict(strict_ok=False, models={"step-42": {**row, key: value}})
            with self.assertRaisesRegex(ValueError, "receipt"):
                verify_receipt(chk, meta, table, other)


if __name__ == "__main__":
    unittest.main()
