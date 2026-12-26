import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_runs import compare


class ComparisonTest(unittest.TestCase):
    def test_actual_inputs(self):
        root = Path(__file__).resolve().parents[1] / "reports"
        a, b = root / "00-scifact-bm25", root / "00-fiqa-bm25"
        report, rows = compare(a, a, "initial", "candidate@20", n=50)
        self.assertEqual(len(rows), 300)
        self.assertEqual(report["metrics"]["ndcg@10"]["delta"], 0)
        self.assertLess(report["metrics"]["candidate_recall"]["delta"], 0)
        with self.assertRaises(ValueError):
            compare(a, b, "initial", "initial", n=50)


if __name__ == "__main__":
    unittest.main()
