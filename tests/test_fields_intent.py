import copy
import math
import unittest

from fieldlab.intent import (
    QUESTIONS,
    RIVAL,
    SHAPES,
    TARGET,
    check_endpoints,
    contest,
    counts,
    inputs,
    outcomes,
)


class TerminalCase(unittest.TestCase):
    ids = [RIVAL, TARGET, "12"]

    def test_direction_is_insufficient_without_bias(self):
        data = contest(self.ids, [0, 4, 1], [0, 1, 0])
        self.assertEqual([data["a"], data["b"]], [4, -1])
        self.assertGreater(data["direction"], 0)
        self.assertGreater(data["bias"], data["direction"])
        self.assertFalse(data["passed"])
        self.assertEqual(data["weaker"], -1)

    def test_two_document_pass_is_not_top_one(self):
        result = contest(self.ids, [0, 2, 3], [3, 1, 2])
        self.assertEqual(result["winners"], ["12", RIVAL])
        self.assertTrue(result["passed"])
        self.assertFalse(result["top_strict"])
        self.assertEqual(result["bias"], 0)

    def test_strict_ties_and_identical_bags(self):
        for row in ([4, 4, 0], [7, 8, 1], [2, 1, 4]):
            result = contest(self.ids, row, row)
            self.assertEqual(result["direction"], 0)
            self.assertFalse(result["passed"])
        result = contest(self.ids, [0, 5, 1], [7, 1, 7])
        self.assertEqual(result["winners"], [TARGET, RIVAL])
        self.assertFalse(result["top_strict"])

    def test_finite_scores_and_unique_documents(self):
        for ids, row in (
            (self.ids, [0, 2, math.nan]),
            (self.ids, [2, 1, -math.inf]),
            ([RIVAL, TARGET, RIVAL], [1, 3, 2]),
            ([TARGET, "12", "13"], [1, 3, 2]),
            (self.ids, [1, 2]),
        ):
            with self.assertRaises(ValueError):
                contest(ids, row, [1, 2, 3])

    def test_all_caps_require_exactly_the_same_question(self):
        table = {str(k): [[0, 1, 2], [1, 0, 2]] * 4 for k in SHAPES}
        table["1"][2] = [3, 2, 1]
        table["5"][1] = [0, 1, 0]
        report = counts(outcomes(self.ids, table))
        self.assertEqual(report["swaps_at_ten"], 3)
        self.assertEqual(report["swaps_all"], 2)
        self.assertTrue(report["original_all"])
        self.assertFalse(report["paired_all"])
        with self.assertRaises(ValueError):
            outcomes(self.ids, {"10": table["10"]})
        table["1"].pop()
        with self.assertRaises(ValueError):
            outcomes(self.ids, table)

    def test_anchors_match_every_document_not_just_the_winner(self):
        ref = [{"width": k, "scores": [[k], *([None] * 254), [-k]]} for k in SHAPES]
        values = {
            model: {str(k): [[sign * k]] for k in SHAPES}
            for model, sign in [("base", 1), ("parent", -1)]
        }
        check_endpoints(values, ref)
        values["parent"]["2"][0][0] += 0.00001
        with self.assertRaisesRegex(ValueError, "Mismatch"):
            check_endpoints(values, ref)

    def test_same_token_multiset_but_different_ids(self):
        trace = [dict(ids=str(i) * 64, bag=str(i // 2) * 64, lengths=[15] * 10) for i in range(8)]
        record = dict(query=QUESTIONS[0][0], tokens=[15] * 10, sha256=trace[0]["ids"])
        inputs(trace, record)
        for key, value in [("lengths", [1] * 10), ("ids", trace[4]["ids"]), ("bag", "4" * 64)]:
            other = copy.deepcopy(trace)
            other[5][key] = value
            with self.assertRaises(ValueError):
                inputs(other, record)
        for left, right in QUESTIONS[1:]:
            replace = left.replace("command", "@").replace("terminal", "command")
            self.assertEqual(replace.replace("@", "terminal"), right)


if __name__ == "__main__":
    unittest.main()
