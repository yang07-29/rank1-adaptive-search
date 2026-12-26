"""Validate explanations against every archived target-domain ranking."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from explain_ranking import contrast, coverage, ledger
from check_weight_effect import compare
from evaluate import read_json


class ExplanationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ledger(ROOT / "reports")

    def test_ledger(self):
        self.assertEqual(coverage(self.data[0]), (381, 381, 176))
        for qid, (orders, _, _) in self.data[0].items():
            a, b, *others = orders["learned@20"]
            for d in [b, *others]:
                _, _, parts, gap = contrast(self.data, qid, a, d)
                self.assertGreaterEqual(gap, 0)
                self.assertAlmostEqual(sum(parts.values()), gap, places=11)

    def test_swapping_reverses_every_term(self):
        for q in ("6800", "4968"):
            a, b, parts, gap = contrast(self.data, q)
            _, _, flipped, reverse = contrast(self.data, q, b, a)
            self.assertEqual(gap, -reverse)
            for k in parts:
                self.assertEqual(parts[k], -flipped[k])

    def test_equal_features_control(self):
        saved = read_json(ROOT / "reports/12-weight-control/fiqa.json")
        computed = compare(self.data)
        for name in ("two_rank_rrf", "five_equal", "five_fitted"):
            self.assertAlmostEqual(computed[name], saved[name], places=12)
        result = computed["fitted_minus_equal"]
        self.assertAlmostEqual(result["delta_ndcg@10"], computed["five_fitted"]-computed["five_equal"])
        self.assertEqual([result[k] for k in ("wins", "ties", "losses")], [48, 585, 15])
        for value, stored in zip(result["ci95"], saved["fitted_minus_equal"]["ci95"], strict=True):
            self.assertAlmostEqual(value, stored, places=12)

    def test_missing_or_invalid_documents(self):
        for args in (("4968", "387022", "387022"), ("4968", "unknown"), ("unknown",)):
            with self.assertRaises(ValueError):
                contrast(self.data, *args)
        q = next(q for q, (o, r, _) in self.data[0].items() if not set(o["initial"]).intersection(r))
        with self.assertRaisesRegex(ValueError, "No judged positive"):
            contrast(self.data, q)
