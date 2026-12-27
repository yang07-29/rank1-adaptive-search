"""CPU checks for the length-bucketing benchmark and its archived FiQA measurements."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARCHIVE = REPORTS / "14-batches"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "train_ext"))
import bench_batches as bench
import check_batches as audit


class BatchLayoutTest(unittest.TestCase):
    def test_sample_membership_is_independent_of_run_order(self):
        # Hash order starts d,b. Preserve source query order, then take the best 20.
        run = {q: {str(i): i for i in range(22)} for q in "abcde"}
        for source, ids in ((run, "bd"), (dict(reversed(run.items())), "db")):
            expected = [(q, str(i)) for q in ids for i in range(21, 1, -1)]
            self.assertEqual(bench.selected(source, 2), expected)
        for count in (0, 6):
            with self.assertRaises(ValueError):
                bench.selected(run, count)

    def test_local_stable_sort_partial_tail_and_inverse_mapping(self):
        lengths = [8, 2, 2, 6, 7, 1, 4]
        baseline = bench.schedule(lengths, 2, 0)
        groups = bench.schedule(lengths, 2, 4)
        self.assertEqual(baseline, [[0, 1], [2, 3], [4, 5], [6]])
        self.assertEqual(groups, [[1, 2], [3, 0], [5, 6], [4]])
        self.assertEqual(bench.padded_slots(lengths, baseline), 16 + 12 + 14 + 4)
        self.assertEqual(bench.padded_slots(lengths, groups), 4 + 16 + 8 + 7)
        scores = [i / 6 for i in range(7)]
        batches = ([scores[i] for i in batch] for batch in groups)
        self.assertEqual(bench.restore(len(scores), groups, batches), scores)

    def test_invalid_shapes_and_scores(self):
        for args in (([], 2, 0), ([0], 1, 0), ([1], 0, 4), ([1], 2, 3), ([1], 2, -2)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bench.schedule(*args)
        for groups, values in (([[0, 0]], [[0, 1]]), ([[0]], [[1]]), ([[-1, 0]], [[1, 0]]),
                               ([[0, 2]], [[1, 0]]), ([[0, 1]], [[0]]), ([[0], [1]], [[1]]),
                               ([[0, 1]], [[0, 1], [1]]), ([[0, 1]], [[0, 1, 0]])):
            with self.subTest(groups=groups, values=values), self.assertRaises(ValueError):
                bench.restore(2, groups, values)
        for bad in (float("nan"), float("inf"), -0.1, 1.1):
            with self.assertRaises(ValueError):
                bench.restore(1, [[0]], [[bad]])


class BatchReportTest(unittest.TestCase):
    def test_replay_published_measurements_and_quality(self):
        timing = audit.read_json(ARCHIVE / "timing.json")
        self.assertEqual((timing["queries"], timing["pairs"], timing["useful_tokens"]), (48, 960, 277317))
        self.assertEqual((timing["batch"], timing["window"], timing["repeats"]), (16, 160, 4))
        for key, slots in (("original", 714064), ("bucketed", 344592)):
            arm = timing["arms"][key]
            self.assertEqual(arm["padded_slots"], slots)
            self.assertEqual(arm["peak_allocated_bytes"], [4786890240] * timing["repeats"])
            self.assertEqual(arm["max_repeat_drift"], 0)
        actual = audit.check(REPORTS)
        expected = audit.read_json(ARCHIVE / "summary.json")
        self.assertEqual(actual.keys(), expected.keys())
        for k in expected.keys() - {"comparison"}:
            self.assertAlmostEqual(actual[k], expected[k], places=12, msg=k)
        comp = actual["comparison"]
        self.assertEqual([comp[k] for k in ("wins", "ties", "losses")], [1, 46, 1])
        for k in ("wins", "ties", "losses", "delta_ndcg@10"):
            self.assertAlmostEqual(comp[k], expected["comparison"][k], places=12)
        for a, b in zip(comp["ci95"], expected["comparison"]["ci95"], strict=True):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(actual["bucketed_ndcg"] - actual["original_ndcg"], comp["delta_ndcg@10"])

    def test_reject_tampered_rows_even_after_rehashing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("14-batches/pairs.jsonl", "14-batches/timing.json", "06-fiqa-rrf-bf16/config.json",
                         "11-pairwise/fiqa/positions.json", "11-pairwise/model.json"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REPORTS / name, root / name)
            pairs = root / "14-batches/pairs.jsonl"
            timing = root / "14-batches/timing.json"
            lines = pairs.read_bytes().splitlines(keepends=True)
            pairs.write_bytes(b"".join([lines[1], lines[0], *lines[2:]]))
            with self.assertRaisesRegex(ValueError, "Changed pairs"):
                audit.check(root)
            record = audit.read_json(timing)
            record["pairs_sha256"] = audit.digest(pairs)
            timing.write_text(json.dumps(record), encoding="utf8")
            # The full transfer ledger is checked separately in the unmocked replay above.
            with patch.object(audit, "reconstruct", return_value={}):
                with self.assertRaisesRegex(ValueError, "Sample or order mismatch"):
                    audit.check(root)
                pairs.write_bytes(b"".join(lines))
                for message, field in (("Padded count", "padded_slots"), ("Timing mismatch", "median_seconds")):
                    record = audit.read_json(ARCHIVE / "timing.json")
                    record["arms"]["bucketed"][field] += 1
                    timing.write_text(json.dumps(record), encoding="utf8")
                    with self.assertRaisesRegex(ValueError, message):
                        audit.check(root)
                record = audit.read_json(ARCHIVE / "timing.json")
                record["calls"][0] = "bucketed"
                timing.write_text(json.dumps(record), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "Unexpected measurement order"):
                    audit.check(root)


if __name__ == "__main__":
    unittest.main()
