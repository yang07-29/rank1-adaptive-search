from unittest import TestCase

from fieldlab.exchange_replay import affected, reveal


class CounterfactualReplay(TestCase):
    def setUp(self):
        self.edit = dict(
            query="two",
            baseline=4,
            forced=8,
            changed=[dict(qid="one", before=8, after=4), dict(qid="two", before=4, after=8)],
        )
        self.plans = {"one": {"counts": {"decision_dp": 8}}, "two": {"counts": {"decision_dp": 4}}}
        self.documents = [str(i) for i in range(20)]
        self.bank = {
            "names": ["fixed4", "fixed8"],
            "queries": {
                q: dict(ids=self.documents, ranks=[list(range(20)), [1, 0] + list(range(2, 20))])
                for q in self.plans
            },
        }

    def test_reveal_cannot_change_proposed_exchange(self):
        frozen = affected(self.edit)
        for mark, sign in [("0", -1), ("1", 1)]:
            labels = {"one": ["19"], "two": [mark]}
            x = reveal(self.edit, self.plans, self.bank, labels)
            self.assertEqual(x["rows"][0]["qid"], "two")
            self.assertEqual(frozen, affected(self.edit))
            self.assertEqual(x["total"], x["rows"][0]["delta"])
            self.assertAlmostEqual(x["total"], sign * (1 - 1 / 1.584962500721156))
            self.assertEqual(x["forum_delta"], x["total"] / 2)

    def test_identity_keeps_the_focal_row(self):
        identity = self.edit | dict(changed=[], forced=4)
        x = reveal(identity, self.plans, self.bank, {"two": ["0"]})
        self.assertEqual(x["total"], 0.0)
        self.assertEqual(x["rows"][0]["earlier"], x["rows"][0]["later"])

    def test_mismatch_is_not_a_valid_counterfactual(self):
        self.plans["one"]["counts"]["decision_dp"] = 6
        with self.assertRaisesRegex(ValueError, "Wrong old depth"):
            reveal(self.edit, self.plans, self.bank, {"one": ["0"], "two": ["1"]})
