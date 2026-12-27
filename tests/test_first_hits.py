"""Regression and counterexample checks for the FiQA first-hit breakdown."""
import csv
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_first_hits import AFTER, BEFORE, audit, band, query_row, summarize
from evaluate import metrics, read_json


class FirstHitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = audit(ROOT / "reports")
        cls.report = json.loads(cls.files["summary.json"])
        cls.table = list(csv.DictReader(io.StringIO(cls.files["per_query.csv"].decode("utf8"))))

    def test_replay_matches_archive(self):
        for name, content in self.files.items():
            self.assertEqual((ROOT / "reports/19-first-hits" / name).read_bytes(), content)
        self.assertEqual(len({r["qid"] for r in self.table}), 648)
        matrix = self.report["matrix"]
        self.assertEqual([sum(row) for row in matrix], [218, 111, 88, 55, 176])
        self.assertEqual([sum(col) for col in zip(*matrix)], [271, 93, 87, 21, 176])
        self.assertEqual(matrix[4], [0, 0, 0, 0, 176])
        self.assertEqual([r[4] for r in matrix], matrix[4])

    def test_top1_interval_and_contributions(self):
        hit = self.report["top1"]
        self.assertEqual([hit[k] for k in ("gained", "lost", "retained")], [62, 9, 209])
        self.assertEqual(hit["retained_same_doc"] + hit["retained_changed_doc"], hit["retained"])
        self.assertEqual(hit["ci95"], [37/648, 69/648])
        self.assertEqual(hit["delta"], 53/648)
        groups = self.report["groups"]
        self.assertEqual(sum(g["count"] for g in groups.values()), 648)
        for group, stats in groups.items():
            total = sum(float(r["delta_ndcg"]) for r in self.table if r["group"] == group)
            self.assertAlmostEqual(total / 648, stats["contribution"])
            self.assertAlmostEqual(total / stats["count"], stats["mean_delta"])
        self.assertAlmostEqual(sum(g["contribution"] for g in groups.values()),
                               self.report["ndcg@10"]["delta"])
        self.assertAlmostEqual(hit["unchanged_contribution"],
                               sum(g["contribution"] for k, g in groups.items() if k not in ("gained", "lost")))

    def test_band_boundaries(self):
        self.assertEqual([band(i) for i in (1, 2, 3, 4, 10, 11, 20, None)], [0, 1, 1, 2, 2, 3, 3, 4])
        for invalid in (0, 21, -1, True, 1.5):
            with self.assertRaises(ValueError):
                band(invalid)

    def test_retained_hit_can_swap_documents(self):
        original = list(map(str, range(20)))
        final = [original[-1]] + original[:-1]
        rel = {"0": 1, "19": 1}
        orders = {BEFORE: original, AFTER: final}
        scores = {name: metrics(order, rel) for name, order in orders.items()}
        row = query_row("example", orders, rel, scores)
        self.assertEqual(row["group"], "retained")
        self.assertNotEqual(row["initial_top_doc"], row["learned_top_doc"])
        self.assertGreater(row["delta_ndcg"], 0)
        with self.assertRaisesRegex(ValueError, "candidate set"):
            query_row("example", {BEFORE: original, AFTER: ["X"]+final[1:]}, rel, scores)
        with self.assertRaisesRegex(ValueError, "candidate coverage"):
            query_row("example", orders, rel, {BEFORE: scores[BEFORE], AFTER: {"first_rank": None}})

    def test_reject_duplicates_and_changed_global_mean(self):
        summary = read_json(ROOT / "reports/06-fiqa-rrf-bf16/eval/summary.json")
        with self.assertRaisesRegex(ValueError, "Duplicate query"):
            summarize(self.table[:-1]+self.table[:1], summary)
        rows = [{**r, **{k: int(r[k]) if r[k] else None for k in ("initial_rank", "learned_rank")},
                 **{k: float(r[k]) for k in ("initial_ndcg", "learned_ndcg", "delta_ndcg")}}
                for r in self.table]
        summary["systems"][BEFORE]["ndcg@10"] += .001
        with self.assertRaisesRegex(ValueError, "mean nDCG"):
            summarize(rows, summary)


if __name__ == "__main__":
    unittest.main()
