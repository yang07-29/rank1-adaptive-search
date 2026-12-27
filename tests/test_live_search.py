"""Exercise the production entrypoint without a local copy of the document collection."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/"scripts"))
from live_search import bundle, search
from evaluate import digest, read_json


class LiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = bundle(BASE/"reports")
        cls.pos = read_json(BASE/"reports/11-pairwise/fiqa/positions.json")["6800"]
        cls.raw = read_json(BASE/"reports/15-evidence/fiqa.json")["6800"]
        cls.head = read_json(BASE/"reports/17-partial/plan.json")["6800"]["head"]

    def test_exact_requests(self):
        for k in (0, 1, 5, 10, 19, 20):
            index, classify = Mock(), Mock()
            index.retrieve.return_value = self.pos, self.raw
            classify.return_value = {d: 0.0 for d in self.head[:k]}
            data = {d: "passage "+d for d in self.head[:k]}
            answer = search("a new query", k, index, data, classify, self.models)
            index.retrieve.assert_called_once_with("a new query")
            if k:
                classify.assert_called_once_with("a new query", data)
            else:
                classify.assert_not_called()
            self.assertEqual(self.head[:k], answer["called"])
            self.assertCountEqual(self.pos, [d["docid"] for d in answer["results"]])
            self.assertEqual(k, sum(d["observed"] is not None for d in answer["results"]))

    def test_bad_request_and_incomplete_scores(self):
        index = Mock()
        index.retrieve.return_value = self.pos, self.raw
        for text, k in [(" ", 1), ("query", 21), ("abc", -1), ("abc", True), ("x"*1001, 1)]:
            with self.assertRaises(ValueError):
                search(text, k, index, {}, None, self.models)
        index.retrieve.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Missing or unpaid"):
            search("q", 10, index, self.pos, lambda q, docs: {}, self.models)


class LiveTraceTest(unittest.TestCase):
    def test_index_provenance_and_timings(self):
        reports = BASE / "reports"
        path = reports / "02-fiqa-hybrid/config.json"
        cfg = read_json(path)
        snapshot = read_json(reports / "18-live/index.json")
        self.assertEqual(snapshot["config_sha256"], digest(path))
        self.assertEqual(snapshot["model_sha256"], cfg["model_sha256"])
        self.assertEqual(snapshot["corpus_sha256"], cfg["input_sha256"]["corpus.jsonl"])
        self.assertEqual((snapshot["documents"], snapshot["dimension"], snapshot["dtype"]), (57638, 384, "float32"))
        for row in self.traces():
            seconds = row["seconds"]
            stages = [seconds[k] for k in ("retrieve_and_plan", "classify", "fuse")]
            self.assertTrue(all(t > 0 for t in stages))
            self.assertAlmostEqual(sum(stages), seconds["request"], places=9)

    @staticmethod
    def traces():
        path = BASE / "reports/18-live/trace.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]

    def test_reproduce_three_live_rankings_from_observed_probabilities(self):
        models = bundle(BASE / "reports")
        traces = self.traces()
        self.assertEqual(len(traces), 3)
        self.assertEqual(len({r["query"] for r in traces}), 3)
        for row in traces:
            with self.subTest(query=row["query"]):
                results = row["results"]
                self.assertEqual(len(results), 20)
                self.assertEqual(len({r["docid"] for r in results}), 20)
                # Reconstruct hybrid order from the source ranks, without using the final order.
                def rrf(r):
                    return sum(1 / (60 + rank) for rank in r["positions"] if rank), r["docid"]
                initial = sorted(results, key=rrf, reverse=True)
                self.assertEqual([r["rrf"] for r in initial], list(range(1, 21)))
                positions = {r["docid"]: r["positions"] for r in initial}
                evidence = {r["docid"]: r["evidence"] for r in initial}
                index = Mock()
                index.retrieve.return_value = positions, evidence

                # No corpus text or estimates are passed to the classifier. Unpaid lookups fail.
                observed = {r["docid"]: r["observed"] for r in initial if r["observed"] is not None}
                self.assertEqual(row["requested"], 10)
                self.assertEqual(len(observed), row["requested"])
                self.assertCountEqual(observed, row["called"])
                corpus = {d: "passage " + d for d in observed}
                classify = Mock(side_effect=lambda q, docs: {d: observed[d] for d in docs})
                answer = search(row["query"], row["requested"], index, corpus, classify, models)
                index.retrieve.assert_called_once_with(row["query"])
                classify.assert_called_once_with(row["query"], corpus)
                self.assertEqual(list(classify.call_args.args[1]), row["called"])
                for field in ("query", "requested", "called"):
                    self.assertEqual(answer[field], row[field])
                for actual, archived in zip(answer["results"], results, strict=True):
                    for field in ("docid", "rrf", "positions", "evidence", "observed"):
                        self.assertEqual(actual[field], archived[field])
                    for field in ("expected_score", "expected_discount"):
                        self.assertAlmostEqual(actual[field], archived[field], places=10)
