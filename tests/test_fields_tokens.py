"""The same sequence length is insufficient to prove equal model inputs."""

import unittest

from fieldlab.tokenizer_check import compare, normalized


class TokenAudit(unittest.TestCase):
    def test_equal_lengths_can_hide_changed_ids(self):
        a, b = [[17, 12], [18, 14], [13]], [[17, 12], [14, 18], [13, 9]]
        d = compare(a, b, b)
        self.assertEqual((d["pairs"], d["different"], d["different_equal_length"]), (3, 2, 1))
        self.assertNotEqual(d["original"], d["merged"])

    def test_wrong_reference(self):
        with self.assertRaisesRegex(Exception, "Default IDs"):
            compare([[1]], [[1]], [[2]])
        with self.assertRaisesRegex(Exception, "Unaligned"):
            compare([[1]], [[1], [1]])

    def test_bpe_serialization_and_order(self):
        old = {"model": {"merges": ["a b", "b c"]}}
        now = {"model": {"merges": [["a", "b"], ["b", "c"]], "ignore_merges": False}}
        self.assertEqual(normalized(old), normalized(now))
        self.assertNotIn("ignore_merges", old["model"])
        now["model"]["merges"].reverse()
        self.assertNotEqual(normalized(old), normalized(now))
        now["model"]["merges"].reverse()
        now["model"]["ignore_merges"] = True
        self.assertNotEqual(normalized(old), normalized(now))

    def test_broken_pair(self):
        with self.assertRaisesRegex(Exception, "Invalid BPE"):
            normalized({"model": {"merges": ["a b c"]}})
