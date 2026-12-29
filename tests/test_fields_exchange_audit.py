"""A local gain can disappear once the other question pays for it."""

from itertools import permutations
from math import log2
import unittest
from fieldlab import exchange_audit as audit
from fieldlab.audit import score


class Audit(unittest.TestCase):
    def setUp(self):
        self.ids = [str(i) for i in range(20)]
        self.before = list(range(20))
        self.after = [1, 0, *range(2, 20)]

    def test_independent_calculation_counts_missing_answers(self):
        for prefix in permutations(range(5)):
            p = list(prefix) + list(range(5, 20))
            rank = [self.ids[j] for j in p]
            for relevant in (["3"], ["0", "11", "91"], ["90"], self.ids[:16]):
                self.assertAlmostEqual(audit.direct(self.ids, p, relevant), score(rank, relevant))
        self.assertAlmostEqual(
            audit.direct(self.ids, self.before, ["0", "1000"]), 1 / (1 + 1 / log2(3))
        )

    def test_archive_row_indexes_larger_shared_id_table(self):
        pool = [str(i) for i in range(53)]
        idx = [52, 22, 10, 31, 14, 23, 15, 11, 39, 9, 35, 25, 19, 40, 27, 32, 16, 34, 47, 44]
        self.assertAlmostEqual(audit.direct(pool, idx, ["52", "1"]), 1 / (1 + 1 / log2(3)))
        for bad in (-1, 53, True, 9, 1.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit.direct(pool, [bad, *idx[1:]], ["52"])
        with self.assertRaises(ValueError):
            audit.direct(pool, idx[:-1], ["52"])
        with self.assertRaises(ValueError):
            audit.direct([*pool, "52"], idx, ["52"])
        audit.validate_depth(idx, [22, 52, *idx[2:]], 2)
        for bad in ([22, 0, *idx[2:]], [52, 10, 22, *idx[3:]], [*idx[:-2], 44, 47]):
            with self.assertRaises(ValueError):
                audit.validate_depth(idx, bad, 2)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            audit.direct(self.ids, self.before, [])
        with self.assertRaises(ValueError):
            audit.direct(self.ids, self.before, ["0", "0"])
        with self.assertRaises(ValueError):
            audit.direct(self.ids, [1] * 20, ["1"])

    def test_explicit_compensation(self):
        row = dict(ids=self.ids, ranks=[self.before, self.after])
        tables = dict(names=["fixed4", "fixed6"], queries=dict(a=row, b=row))
        labels = {"a": ["1"], "b": ["1"]}
        plans = {"a": {"counts": {"decision_dp": 4}}, "b": {"counts": {"decision_dp": 6}}}
        edit = dict(
            query="a",
            baseline=4,
            forced=6,
            predicted_delta=-7,
            changed=[dict(qid="b", before=6, after=4), dict(qid="a", before=4, after=6)],
        )
        ref = {q: {4: 1 / log2(3), 6: 1.0} for q in plans}
        r = audit.single(edit, plans, tables, labels, ref)
        self.assertAlmostEqual(r["focus"], 1 - 1 / log2(3))
        self.assertAlmostEqual(r["others"], -r["focus"])
        self.assertEqual(r["outcome"]["rows"][0]["qid"], "a")
        self.assertEqual(r["result"], "same")
        ref["b"][4] = 0.1
        with self.assertRaisesRegex(ValueError, "archived ranking"):
            audit.single(edit, plans, tables, labels, ref)

    def test_do_not_count_no_op_as_a_real_revert(self):
        same = dict(edit=dict(changed=[], forced=6), result="same")
        flips = [
            dict(edit=dict(changed=[1], forced=k), result="down", focus=0.1, others=-0.3)
            for k in (2, 6, 8, 10)
        ]
        summary = audit.profile([("unix", x) for x in [same, *flips]])
        self.assertEqual(summary["all"], {"unchanged": 1, "down": 4})
        self.assertEqual(summary["forced_six"], {"down": 1})
        self.assertEqual(summary["focus_others"], {"up_down": 1})
        with self.assertRaisesRegex(ValueError, "Missing decisions"):
            audit.profile([("unix", same)])


if __name__ == "__main__":
    unittest.main()
