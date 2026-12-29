import unittest

from fieldlab.cases import diff_flags, metadata, source_link
from fieldlab.contamination import banner, inspect, query_links


class CaseTests(unittest.TestCase):
    def test_input_flags(self):
        self.assertTrue(banner(" > **Possible Duplicate:**   >  Some text"))
        self.assertTrue(banner("This question already has an answer here"))
        self.assertFalse(banner("How can I find duplicate questions?"))
        self.assertFalse(banner("How to avoid duplicate file downloads?"))
        self.assertTrue(query_links("see https://unix.stackexchange.com/q/3/112", "unix", "3"))
        self.assertFalse(query_links("https://unix.stackexchange.com/questions/33/", "unix", "3"))
        self.assertFalse(query_links("//english.stackexchange.com/q/3", "unix", "3"))
        q = "Which processes are listening on my port?"
        self.assertEqual(inspect("unix", "3", q, "Another title", q.upper(), False), ["body_phrase"])
        self.assertEqual(inspect("unix", "3", "Hi", "hi", "hi", False), ["equal_title"])
        self.assertIn("softwareengineering.stackexchange.com", source_link("programmers", "345"))

    def test_failure_classification_and_no_hidden_scores(self):
        before = list(map(str, range(20)))
        after = before[2:] + before[:2]
        orders = {
            "full_rrf": before,
            "joint": before,
            "fixed0": before,
            "fixed10": after,
            "fixed6": before,
            "probe6": after,
        }
        self.assertEqual(diff_flags(orders, {"2": 1}), ["promote", "gain"])
        self.assertEqual(diff_flags(orders, {"0": 1}), ["demote", "loss"])
        self.assertEqual(diff_flags(orders, {"32": 1}), ["unseen"])
        info = dict(
            orders=orders,
            allocation={"counts": {"probe6": 2}},
            positives={"2": 1},
            details={d: dict(margin=float(d), tokens=15, cheap=0.7) for d in before[:10]},
        )
        self.assertIsNone(metadata(info, "probe6", "2")["margin"])
        self.assertEqual(metadata(info, "probe6", "1")["tokens"], 15)
        self.assertIsNone(metadata(info, "joint", "1")["cheap"])
        self.assertIsNone(metadata(info, "fixed6", "7")["tokens"])
        self.assertEqual(metadata(info, "fixed10", "7")["margin"], 7.0)
