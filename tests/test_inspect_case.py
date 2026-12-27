"""Check the case CLI against independent query-level metric exports."""
from contextlib import redirect_stdout
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from inspect_case import REPORTS, inspect_case, table


class CaseTest(unittest.TestCase):
    def test_figure_cases_and_query_metrics(self):
        cases = {
            "6800": ("35191", [14, 3, 3, 1, 1, 1, 1], True),
            "5616": ("391291", [9, 11, 3, 11, 8, 8, 3], False),
            "42": ("331981", [6, 8, 8, 9, 19, 19, 16], True),
            "3830": ("54952", [3, 5, 1, 2, 1, 3, 1], True),
            "10039": ("67785", [8, 1, 1, 3, 3, 3, 3], True),
        }
        reference = {}
        for path in ("06-fiqa-rrf-bf16/eval/per_query.csv", "17-partial/per_query.csv"):
            with (REPORTS/path).open(encoding="utf8", newline="") as f:
                for r in csv.DictReader(f):
                    if r["qid"] in cases:
                        reference[r["qid"], r["system"]] = r
        for q, (d, ranks, read) in cases.items():
            with self.subTest(qid=q):
                case = inspect_case(q, d)
                self.assertTrue(case["positive"])
                self.assertEqual([r["rank"] for r in case["rows"]], ranks)
                self.assertEqual([r["read"] for r in case["rows"][3:6]], [read]*3)
                for row in case["rows"]:
                    ref = reference[q, row["system"]]
                    self.assertEqual(row["first_rank"], int(ref["first_rank"]))
                    self.assertAlmostEqual(row["ndcg"], float(ref["ndcg@10"]), places=12)
                    self.assertEqual(row["pairs"], int(ref.get("qwen_pairs") or ref["planned_pairs"]))

    def test_default_and_nonpositive_document(self):
        self.assertEqual(inspect_case("3451")["docid"], "26292")  # two in-pool positives
        case = inspect_case("6800", "44461")
        self.assertFalse(case["positive"])
        self.assertEqual((case["rows"][0]["rank"], case["rows"][0]["first_rank"]), (1, 14))
        text = io.StringIO()
        with redirect_stdout(text):
            table(case)
        self.assertIn("不能据此判定不相关", text.getvalue())

    def test_no_positives_in_pool(self):
        case = inspect_case("4641")
        self.assertIsNone(case["docid"])
        self.assertEqual(case["positives"], 5)
        for row in case["rows"]:
            self.assertEqual((row["rank"], row["read"], row["first_rank"], row["ndcg"]),
                             (None, None, None, 0.0))

    def test_cli_without_packages_and_bad_ids(self):
        def run(*args):
            return subprocess.run([sys.executable, "-B", "-S", str(ROOT/"scripts/inspect_case.py"), *args],
                                  env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                                  capture_output=True, encoding="utf8")
        ok = run("--qid", "5616", "--docid", "391291")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("0.315465", ok.stdout)
        for args in (("--qid", "no_such_id"), ("--qid", "5616", "--docid", "35191")):
            result = run(*args)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
