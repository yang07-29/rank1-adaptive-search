import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_rank1 import TokenMeter, select, verify_rows, load_texts


class RunnerTest(unittest.TestCase):
    def test_sampling_and_ties(self):
        scores = {"q1": {"d1": 7, "d2": 7}, "q2": {"d2": 3, "d1": 4}}
        self.assertEqual(select(scores, 1, 1), [("q1", "d1")])
        self.assertEqual(select(scores, 2, policy={"q1": 0, "q2": 1}), [("q2", "d1")])
        with self.assertRaises(ValueError):
            select(scores, 3)

    def test_meter_accounts_for_repair(self):
        def result(n, labels):
            return NS(outputs=[NS(token_ids=list(range(n)), logprobs=[labels], finish_reason="stop")])
        calls = iter([[result(21, {1: .9, 2: .1}), result(117, {1: .9})], [result(1, {1: .4, 2: .6})]])
        meter = TokenMeter(NS(generate=lambda *a: next(calls)), 1, 2)
        meter.generate(["a", "b"], None)
        meter.generate(["b-final"], None)
        self.assertEqual(meter.tokens, [21, 118])
        self.assertEqual(meter.retry, [False, True])

    def test_inputs_and_corrupt_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "records.jsonl"
            f.write_text(json.dumps({"_id": 5, "title": "A", "text": "B"}))
            self.assertEqual(load_texts(f, {"5"}, True), {"5": "A B"})
            with self.assertRaises(KeyError):
                load_texts(f, {"2"})
            f.write_text(json.dumps(dict(qid="a", docid="b", score=0.2, tokens=4)))
            self.assertEqual(len(verify_rows(f, [("a", "b")])), 1)
            with self.assertRaises(ValueError):
                verify_rows(f, [("a", "other")])

if __name__ == "__main__":
    unittest.main()
