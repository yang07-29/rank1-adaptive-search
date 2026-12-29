from copy import deepcopy
import unittest

from fieldlab.packing import ARMS
from fieldlab.packing_cases import one_output, ranks


class PairedBatch(unittest.TestCase):
    def test_third_score_reverses_first_two(self):
        a = dict(
            observed={"a": 1.0, "b": 1.2, "c": 0.99}, bill=3, ids=list("abcd"), initial=list("bcad")
        )
        b = deepcopy(a)
        b["observed"]["c"] = 1.1
        b["ids"] = list("bacd")
        first, second = ranks(a), ranks(b)
        self.assertEqual(first["a"]["value"], first["b"]["value"])
        self.assertEqual(first["b"], {**second["b"], "final": 2})
        self.assertGreater(second["b"]["value"], second["a"]["value"])
        b["ids"] = list("abcd")
        with self.assertRaisesRegex(ValueError, "ranking"):
            ranks(b)

    def test_repeated_questions_are_not_new_data(self):
        cycle = [dict(method=m, output=[m]) for m in ARMS]
        four = [deepcopy(cycle) for _ in range(4)]
        four[-1].reverse()
        self.assertEqual(len(one_output(four)), 4)
        four[-1][0]["output"].append("changed")
        with self.assertRaisesRegex(ValueError, "differ"):
            one_output(four)
        with self.assertRaisesRegex(ValueError, "four"):
            one_output(four[:3])


if __name__ == "__main__":
    unittest.main()
