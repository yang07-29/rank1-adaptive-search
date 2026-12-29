import unittest
import numpy as np

from fieldlab.no_banner import match, compare
from fieldlab.body_report import clean


class MaskTests(unittest.TestCase):
    def test_paired_lengths_retain_ids(self):
        names = ["B", "A", "D", "C", "E"]
        a = np.array([25, 10, 10, 10, 80])
        b = np.array([5, 3, 3, 3, 5])
        pairs = match(names, {"A", "B"}, a, b)
        self.assertEqual(pairs, [["A", "C", 7, 7, 3, 3], ["B", "D", 20, 7, 5, 3]])
        ii = [4, 2, 0, 3, 1]
        self.assertEqual(pairs, match([names[i] for i in ii], ["B", "A"], a[ii], b[ii]))
        with self.assertRaises(ValueError):
            match(names, {"B", "A", "C"}, a, b)
        with self.assertRaises(ValueError):
            match(names, {"B"}, a, b + 12)

    def test_direct_text_rule(self):
        self.assertTrue(clean({}))
        self.assertTrue(clean({"5": ["banner"]}))
        self.assertFalse(clean({"4": ["banner", "body_phrase"]}))
        self.assertFalse(clean({"4": ["query_link"]}))
        self.assertFalse(clean({"5": ["equal_title"]}))

    def test_no_lexical_candidates(self):
        values = [{}, {str(i): 25 - i for i in range(25)}]
        scores = compare(values, [1] * 10, [1] * 10)
        self.assertTrue(all(r == list(values[1])[:20] for r in scores.values()))
