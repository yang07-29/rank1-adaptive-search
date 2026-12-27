"""Exercise the production entrypoint without a local copy of the document collection."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/"scripts"))
from live_search import bundle, search
from evaluate import read_json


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
