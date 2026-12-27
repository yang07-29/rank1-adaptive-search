"""Tests for query hits, document exchanges and the fixed-budget audit."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from audit_unread import AFTER, BEFORE, audit, load_orders, publish, summarize


class UnreadTest(unittest.TestCase):
    def test_query_hits_and_exchanged_pairs_use_different_units(self):
        # One query trades two relevant documents for one. The query is
        # still a hit; a second query with no in-pool positives is still a miss.
        ids = [str(i) for i in range(20)]
        before = {"A": ids, "B": ids}
        after = {"A": ids[:8] + ids[10:12] + ids[8:10] + ids[12:], "B": ids}
        labels = {"A": {"8": 1, "9": 1, "11": 1}, "B": {("outside", 0): 1}}
        result, rows = summarize(before, after, labels)
        counts = result["top10"]
        self.assertEqual((1, 2), (counts["unread_relevant"], counts["displaced_relevant"]))
        self.assertEqual((1, 1, 0, 0), tuple(counts[k] for k in ("both", "neither", "gained", "lost")))
        self.assertEqual(rows[0]["incoming_relevant"], "11")
        self.assertEqual(rows[0]["outgoing_relevant"], "8 9")
        self.assertEqual(result["by_rank"][9]["unread_relevant"], 1)
        self.assertEqual(result["paired"]["p_value"], 1.0)

    def test_exact_query_test_is_two_sided(self):
        ids = [str(i) for i in range(20)]
        before = {str(i): ids for i in range(6)}
        after = {q: ids[10:]+ids[:10] for q in before}
        labels = {q: {"11": 1} for q in before}
        for a, b in [(before, after), (after, before)]:
            result, _ = summarize(a, b, labels)
            self.assertEqual(result["paired"]["p_value"], 2/64)

    def test_changed_calls_duplicates_and_wrong_control_fail(self):
        ids = [str(d) for d in range(20)]
        plan = {"q": {"rrf": ids, "head": ids}}
        rows = [dict(qid="q", system=name, order=ids, called=ids[:10]) for name in (BEFORE, AFTER)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.jsonl"

            def check(records):
                path.write_text("".join(json.dumps(r)+"\n" for r in records), encoding="utf8")
                return load_orders(path, plan, {"q": ids})

            self.assertEqual(check(rows)[AFTER]["q"], ids)
            for changed in ([*rows, rows[0]], rows[:1],
                            [rows[0], dict(rows[1], called=ids[1:11])],
                            [rows[0], dict(rows[1], order=ids[:10]*2)],
                            [dict(rows[0], order=list(reversed(ids))), rows[1]]):
                with self.assertRaises(ValueError):
                    check(changed)

    def test_frozen_counts_and_check_mode(self):
        reports = ROOT/"reports"
        result, detail = audit(reports)
        publish(reports/"20-unread", result, detail, check=True)
        self.assertEqual(len(detail), 648)
        top = result["top10"]
        self.assertEqual(result["paired"]["discordant"], 15)
        self.assertAlmostEqual(result["paired"]["p_value"], 0.3017578125)
        self.assertEqual([607, 1307, 25, 13, 430, 435, 10, 5], [top[k] for k in (
            "queries_with_unread", "unread", "unread_relevant", "displaced_relevant",
            "hit_before", "hit_after", "gained", "lost")])
        self.assertEqual([0]*6+[3, 4, 7, 11], [r["unread_relevant"] for r in result["by_rank"][:10]])
        self.assertIn({"qid": "5616", "incoming_relevant": ["391291"], "outgoing_relevant": []},
                      result["cases"]["gained"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            publish(out, result, detail)
            path = out/"per_query.csv"
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "stale"):
                publish(out, result, detail, check=True)
            self.assertEqual(path.read_bytes(), b"changed")


if __name__ == "__main__":
    unittest.main()
