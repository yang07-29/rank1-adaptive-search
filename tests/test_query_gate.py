"""Check routing before target outcomes exist and replay against the published gate ledger."""
import csv
from pathlib import Path
import shutil
from statistics import fmean
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import query_gate as gate

REPORTS = ROOT / "reports"
FROZEN = REPORTS / "13-query-gate"


class QueryGateTest(unittest.TestCase):
    def test_target_files_can_be_absent_when_freezing(self):
        # Build a tiny input tree containing the source ledger and ONLY FiQA positions.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("06-scifact-rrf-bf16", "10-scifact-transfer", "11-pairwise/scifact"):
                shutil.copytree(REPORTS / folder, root / folder)
            for name in ("model.json", "manifest.json", "fiqa/positions.json"):
                path = Path("11-pairwise") / name
                (root / path).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(REPORTS / path, root / path)
            out = root / "new"
            gate.freeze(root, out)
            self.assertFalse((out / "evaluation.json").exists())
            actual = gate.read_json(out / "priority.json")
            saved = gate.read_json(FROZEN / "priority.json")
            self.assertEqual(sorted(actual), sorted(saved))
            for q in actual:
                for u, v in zip(actual[q], saved[q], strict=True):
                    self.assertAlmostEqual(u, v, places=9)
            with (out / "priority.json").open("a", encoding="utf8") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "Changed priority"):
                gate.evaluate(root, out)

    def test_invalid_ranks_and_quotas(self):
        docs = {str(i): [i, 0] for i in range(1, 21)}
        self.assertEqual(gate.signals(docs)[-2:], [0, 0])
        for bad in (dict(reversed(list(docs.items()))), {**docs, "9": [0, 0]},
                    {**docs, "9": [0, 101]}, {**docs, "9": [0, True]}, {"one": [1, 1]}):
            with self.assertRaises(ValueError):
                gate.signals(bad)
        for count in (-1, 4, 1.7):
            with self.assertRaises(ValueError):
                gate.choose({"b": .1, "a": .1, "c": .9}, count)
        self.assertEqual(gate.choose({"b": .1, "a": .1, "c": .9}, 2), {"c", "a"})

    def test_uniform_expectation_and_hindsight_at_every_quota(self):
        # One useful, one harmful and two neutral calls, with a deliberately poor learned order.
        ids = ["a", "b", "c", "d"]
        rows = {q: [i, -i] for i, q in enumerate(ids)}
        data = {q: (None, None, {"retrieval_only": {"ndcg@10": a}, "learned@20": {"ndcg@10": b}})
                for q, (a, b) in zip(ids, [(0, 1), (1, 0), (0, 0), (1, 1)])}
        with patch.object(gate, "SAMPLES", 20):
            vals = gate.replay(rows, data)
        self.assertEqual([r["qwen_pairs"] for r in vals], [0, 20, 40, 60, 80])
        self.assertEqual([r["ndcg@10"]["random_expected"] for r in vals], [.5]*5)
        self.assertEqual([r["ndcg@10"]["oracle"] for r in vals], [.5, .75, .75, .75, .5])
        self.assertEqual(vals[3]["ndcg@10"]["ridge"], .25)

    def test_reconstruct_each_published_budget(self):
        report = gate.read_json(FROZEN / "evaluation.json")
        self.assertEqual(gate.digest(FROZEN / "decisions.csv"), report["decisions_sha256"])
        self.assertEqual(gate.digest(FROZEN / "frozen.json"), report["frozen_sha256"])
        with (FROZEN / "decisions.csv").open(encoding="utf8", newline="") as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data), 648)
        for arm in ("ridge", "disagreement"):
            order = sorted(data, key=lambda x: int(x[arm+"_rank"]))
            self.assertEqual([int(x[arm+"_rank"]) for x in order], list(range(1, 649)))
            for row in report["budgets"]:
                n = 648 * row["percent"] // 100
                self.assertEqual(row["qwen_pairs"], n*20)
                values = [float(r["qwen_ndcg" if i < n else "retrieval_ndcg"]) for i, r in enumerate(order)]
                self.assertAlmostEqual(fmean(values), row["ndcg@10"][arm])
                self.assertLessEqual(fmean(values), row["ndcg@10"]["oracle"]+1e-12)


if __name__ == "__main__":
    unittest.main()
