"""Verify the real CPU run without torch, weights, raw texts or a cluster."""
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARCHIVE = REPORTS / "16-partial-cpu"
sys.path.insert(0, str(ROOT / "train_ext"))
import bench_partial as bench


class PartialPolicyTest(unittest.TestCase):
    def test_three_mode_pilot_is_kept_separate(self):
        folder = ARCHIVE / "pilot"
        layout, _ = bench.protocol(REPORTS)
        saved = bench.read_json(folder / "summary.json")
        self.assertEqual(saved["rows_sha256"], bench.digest(folder / "rows.json"))
        self.assertEqual(saved["config_sha256"], bench.digest(folder / "config.json"))
        self.assertEqual(bench.read_json(folder / "config.json")["queries"], list(layout["full"]))
        with patch.object(bench, "MODES", ("full", "prefix", "whole")):
            calculated = bench.summary(layout, bench.read_rows(folder / "rows.json"))
        self.assertEqual(calculated["arms"], saved["arms"])
        self.assertEqual(calculated["timed_pairs"], 480)

    def test_exact_sample_order_and_whole_query_selection(self):
        layout, meta = bench.protocol(REPORTS)
        positions = bench.read_json(REPORTS / "11-pairwise/fiqa/positions.json")
        retrieval = bench.read_json(REPORTS / "11-pairwise/fiqa/retrieval_only.json")
        hashed = sorted(positions, key=lambda q: hashlib.sha256(f"partial-17:{q}".encode()).hexdigest())
        expected = [q for q in positions if q in set(hashed[:12])]
        self.assertEqual(expected, meta["queries"])
        self.assertEqual(expected, ["8789", "4265", "5940", "4714", "4955", "7344",
                                    "5616", "7431", "2589", "7700", "4863", "94"])
        with (REPORTS / "13-query-gate/decisions.csv").open(encoding="utf8", newline="") as f:
            ranks = {r["qid"]: int(r["disagreement_rank"]) for r in csv.DictReader(f)}
        admitted = set(sorted(expected, key=ranks.get)[:6])
        self.assertEqual(admitted, {"5940", "4714", "7344", "5616", "2589", "4863"})
        for q in expected:
            docs = list(positions[q])
            self.assertEqual(layout["full"][q], docs)
            self.assertEqual(layout["prefix"][q], docs[:10])
            self.assertEqual(layout["whole"][q], docs if q in admitted else [])
            reference = sorted(((score, d) for d, score in retrieval[q].items()), reverse=True)
            self.assertEqual(layout["head"][q], [d for _, d in reference[:10]])
        tasks = list(bench.order(layout))
        self.assertEqual(len(tasks), 48)
        for mode in bench.MODES:
            self.assertEqual([q for m, q, _ in tasks if m == mode], expected)
            self.assertEqual(sum(m == mode for m, _, _ in tasks[::4]), 3)

    def test_head_uses_descending_text_ids_for_tied_scores(self):
        positions = {str(i): [str(j) for j in range(20)] for i in range(12)}
        ranks = {str(i): i + 1 for i in range(12)}
        retrieval = {q: dict.fromkeys(docs, 1.0) for q, docs in positions.items()}
        head = bench.plans(positions, ranks, retrieval)["head"]
        self.assertEqual(head["0"][:4], ["9", "8", "7", "6"])
        retrieval["0"]["9"] = math.nan
        with self.assertRaises(ValueError):
            bench.plans(positions, ranks, retrieval)

    def test_head_matches_frozen_three_feature_admission(self):
        layout, _ = bench.protocol(REPORTS)
        positions = bench.read_json(REPORTS / "11-pairwise/fiqa/positions.json")
        bundle = bench.read_json(REPORTS / "11-pairwise/model.json")
        w = bundle["retrieval_only"]["full"]["weights"]
        self.assertEqual((w["classifier_discount"], w["p_true"]), (0, 0))

        def discount(r):
            return 1 / math.log2(r + 1) if r else 0

        for q, ids in layout["head"].items():
            raw = {}
            for index, (doc, (bm, bge)) in enumerate(positions[q].items(), 1):
                raw[doc] = math.fsum((w["bm25_discount"] * discount(bm),
                                      w["bge_discount"] * discount(bge),
                                      w["rrf_discount"] * discount(index)))
            expected = sorted(raw, key=lambda d: (raw[d], d), reverse=True)[:10]
            self.assertEqual(ids, expected)
        overlap = sum(len(set(ids) & set(layout["prefix"][q])) for q, ids in layout["head"].items())
        self.assertEqual(overlap, 101)

    def test_actual_admission_matches_the_frozen_plan(self):
        layout, _ = bench.protocol(REPORTS)
        folder = REPORTS / "17-partial"
        self.assertEqual(bench.digest(folder / "plan.json"),
                         bench.read_json(folder / "frozen.json")["plan_sha256"])
        plan = bench.read_json(folder / "plan.json")
        for q in layout["full"]:
            self.assertEqual(layout["head"][q], plan[q]["head"][:10])
            self.assertEqual(layout["prefix"][q], plan[q]["rrf"][:10])
        # The independent sample has its own 6-of-12 quota, not 324-of-648.
        local = {q for q, ds in layout["whole"].items() if ds}
        shared = {q for q in layout["full"] if plan[q]["disagreement"]}
        self.assertEqual(local - shared, {"7344"})
        self.assertEqual(shared - local, set())

    def test_invalid_input_is_rejected(self):
        positions = {str(i): list(range(20)) for i in range(12)}
        ranks = {str(i): i + 1 for i in range(12)}
        retrieval = {q: dict.fromkeys(docs, 1.0) for q, docs in positions.items()}
        for bad in ({}, dict(ranks, extra=1), {**ranks, "1": 1}):
            with self.assertRaises(ValueError):
                bench.plans(positions, bad, retrieval)
        for docs in ([1] * 20, list(range(19))):
            with self.assertRaises(ValueError):
                bench.plans({**positions, "4": docs}, ranks, retrieval)


class PartialLedgerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout, cls.meta = bench.protocol(REPORTS)
        cls.rows = bench.read_rows(ARCHIVE / "rows.json")

    def test_replay_all_timings_and_budgets(self):
        config = bench.read_json(ARCHIVE / "config.json")
        self.assertEqual({k: config[k] for k in self.meta}, self.meta)
        # Archive the original measurement version. The checkpoint reader was fixed after launch.
        self.assertIn(config["script_sha256"], (bench.digest(ROOT / "train_ext/bench_partial.py"),
                        "d85c3d0b5ed28bf8f43412bf2c1653234512ae3e5b0ccf43e394be9145aa6324"))
        self.assertEqual((config["device"], config["dtype"], config["batch"], config["repeats"]),
                         ("cpu", "float32", 2, 1))
        saved = bench.read_json(ARCHIVE / "summary.json")
        self.assertEqual(saved["rows_sha256"], bench.digest(ARCHIVE / "rows.json"))
        self.assertEqual(saved["config_sha256"], bench.digest(ARCHIVE / "config.json"))
        rebuilt = bench.summary(self.layout, self.rows)
        for key, value in rebuilt.items():
            self.assertEqual(saved[key], value)
        self.assertEqual(rebuilt["timed_pairs"], 600)
        for mode, queries, count in (("full", 12, 240), ("prefix", 12, 120), ("whole", 6, 120), ("head", 12, 120)):
            rows = [r for r in self.rows if r["mode"] == mode]
            arm = saved["arms"][mode]
            self.assertEqual((arm["active_queries"], arm["scored_pairs"]), (queries, count))
            self.assertEqual(sum(len(r["pairs"]) for r in rows), count)
            self.assertAlmostEqual(math.fsum(r["seconds"] for r in rows), arm["seconds"], places=9)
            for row in rows:
                # Independent check for length-sorted batches of two, including skipped queries.
                lengths = sorted(p["length"] for p in row["pairs"])
                self.assertEqual(row["padded_slots"], 2 * sum(lengths[1::2]))
                self.assertEqual(row["useful_tokens"], sum(lengths))
                self.assertEqual(row["seconds"] > 0, bool(lengths))

    def test_resume_only_at_a_valid_task_boundary(self):
        checkpoint = Mock()
        for n in (0, 1, 17, 48):
            checkpoint.read_text.return_value = json.dumps(self.rows[:n])
            restored = bench.read_rows(checkpoint)
            bench.check_rows(self.layout, restored)
            remaining = list(bench.order(self.layout))[len(restored):]
            expected = [(r["mode"], r["qid"], [p["docid"] for p in r["pairs"]]) for r in self.rows[n:]]
            self.assertEqual(remaining, expected)
        for invalid in ("{}", "[42]", '[{"qid":"1","qid":"2"}]', "["):
            checkpoint.read_text.return_value = invalid
            with self.assertRaises(ValueError):
                bench.read_rows(checkpoint)
        for invalid in (self.rows[1:], self.rows + self.rows[:1], self.rows[::-1]):
            with self.assertRaises(ValueError):
                bench.check_rows(self.layout, invalid)
        with self.assertRaises(ValueError):
            bench.summary(self.layout, self.rows[:-1])

    def test_reject_changed_score_identity_time_or_length(self):
        for field, value in (("score", math.nan), ("score", 1.1), ("docid", "wrong"), ("length", 0)):
            rows = copy.deepcopy(self.rows[:1])
            rows[0]["pairs"][0][field] = value
            with self.assertRaises(ValueError):
                bench.check_rows(self.layout, rows)
        for field, value in (("seconds", 0), ("seconds", math.inf), ("scored_pairs", 10),
                             ("useful_tokens", 0), ("padded_slots", 1), ("process_peak_rss_kib", -1)):
            rows = copy.deepcopy(self.rows[:1])
            rows[0][field] = value
            with self.assertRaises(ValueError):
                bench.check_rows(self.layout, rows)
        dropped = copy.deepcopy(self.rows[:3])
        dropped[2]["seconds"] = 0.5  # No model call for 8789 under the whole-query policy.
        with self.assertRaises(ValueError):
            bench.check_rows(self.layout, dropped)
        pair = self.rows[0]["pairs"][0]
        lengths = {(self.rows[0]["qid"], pair["docid"]): pair["length"] + 1}
        with self.assertRaises(ValueError):
            bench.check_rows(self.layout, self.rows[:1], lengths)


if __name__ == "__main__":
    unittest.main()
