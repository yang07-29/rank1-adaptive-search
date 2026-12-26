import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_demo import offsets, replay


class DemoTest(unittest.TestCase):
    def setUp(self):
        self.run = {"q": {str(i): 20 - i for i in range(21)}}
        self.scores = {"q": {str(i): (i / 20, 1, 0.5) for i in range(20)}}
        self.qrels = {"q": {"0": 1, "20": 1}}

    def test_missing_relevant_document_contributes_to_denominator(self):
        mask = offsets(self.run, self.qrels, self.scores)["q"]
        self.assertEqual(mask, {"positives": 2, "ranks": [1]})
        _, _, rows = replay(self.scores["q"], mask)
        self.assertAlmostEqual(rows["initial"]["recall@10"], 0.5)
        self.assertAlmostEqual(rows["rerank@20"]["ndcg@10"], 0)
        self.assertLess(rows["initial"]["ndcg@10"], 1)

    def test_invalid_offsets_and_changed_order(self):
        for ranks in ([0], [2, 2], [21]):
            with self.assertRaises(ValueError):
                replay(self.scores["q"], {"positives": 2, "ranks": ranks})
        self.run["q"]["20"] = 999
        with self.assertRaises(ValueError):
            offsets(self.run, self.qrels, self.scores)
