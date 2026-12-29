import copy
import unittest

import numpy as np

from fieldlab import examples
from fieldlab.io import read
from fieldlab.policy import mix


class ExampleTests(unittest.TestCase):
    def test_math_and_recorded_inputs(self):
        saved = examples.load()
        self.assertEqual(list(saved), ["port", "stop"])
        for card, pair in saved.values():
            self.assertNotIn("reader_inputs", card)
            for arm, name in (("base", "base"), ("lora", "lora")):
                ranks = pair["orders"][name]
                self.assertEqual(ranks[10:], card["orders"]["joint"][10:])
                scores = pair["reader_scores"][arm]
                front = card["orders"]["fixed0"]
                for w in (0, 0.25, 0.5, 0.75, 1):
                    trial = examples.with_weight(card, pair, arm, w)
                    expect = mix(front, [scores[d] for d in front[:10]], w)
                    self.assertEqual(trial["orders"]["fixed10"], expect)
                    self.assertFalse(trial["positives"])
                    self.assertIsNone(trial["costs"])

    def test_ties_follow_input_order(self):
        data = np.random.default_rng(963)
        ids = list(map(str, range(20)))
        for _ in range(20):
            scores = data.integers(-2, 2, size=10).tolist()
            for w in (0, 0.25, 0.5, 0.75, 1):
                answer = examples.merge(ids, dict(zip(ids[:10], scores, strict=True)), w)
                self.assertEqual(answer, mix(ids, scores, w))

    def test_titles_are_display_only(self):
        data = read(examples.FILE)
        paper = data["samples"]["port"]
        wrong = copy.deepcopy(paper)
        wrong["topics"] = {k: "one new note" for k in wrong["topics"]}
        first = examples.card(paper, data["config"])
        second = examples.card(wrong, data["config"])
        self.assertEqual(first[0]["orders"], second[0]["orders"])
        self.assertEqual(first[1]["orders"], second[1]["orders"])
        obfuscated = examples.describe({**first[0], "titles": {"9252": "raw", "999999": "private"}})
        self.assertEqual(obfuscated["titles"]["999999"], "帖子 #999999")
        self.assertEqual(obfuscated["titles"]["9252"], paper["topics"]["9252"])
        self.assertEqual(first[0]["orders"], obfuscated["orders"])

    def test_no_substitution_of_a_different_ranking(self):
        data = read(examples.FILE)
        row = data["samples"]["stop"]
        row["raw"]["base"][0:2] = row["raw"]["base"][:2][::-1]
        with self.assertRaisesRegex(ValueError, "raw reader order"):
            examples.card(row, data["config"])


if __name__ == "__main__":
    unittest.main()
