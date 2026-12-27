"""Checks for the frozen transfer test. No model downloads."""
from pathlib import Path
import sys
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/"scripts"))
from cqa_setup import choose, norm, GROUPS, N
from cqa_predict import ALL
from cqa_evaluate import compare, measurement, uncertainty, verdict, summary


class CqaTest(unittest.TestCase):
    def test_label_blind(self):
        vals = {"1":"A", "2":"Ａ ", "3":"B", "4":"C", "5":"d"}
        data = choose("forum",vals,{"d"},3)[0]
        back = choose("forum",dict(reversed(list(vals.items()))),{"d"},3)[0]
        self.assertEqual(data,back)
        self.assertEqual({norm(vals[q]) for q in data},{"a","b","c"})

    def test_registered_rule(self):
        self.assertFalse(verdict([1.]*7+[0.]*5,.001)["stable"])
        self.assertFalse(verdict([1.]*8+[0.]*4,0.)["stable"])
        self.assertFalse(verdict([1.]*8+[-2.]*4,.001)["stable"])
        self.assertTrue(verdict([1.]*8+[0.]*4,.001)["stable"])
        self.assertEqual(compare([1.,-1e-12,0.,1e-12,-.01]),dict(wins=1,ties=3,losses=1))

    def test_stratified_constant_within_forum(self):
        a = [[i/12]*N for i in range(12)]
        result = uncertainty(a,400)
        self.assertEqual(result,uncertainty(a,400))
        self.assertAlmostEqual(result["delta"],11/24)
        for limit in result["stratified_ci"]:
            self.assertAlmostEqual(limit,11/24)
        self.assertLess(result["forum_resample_ci"][0],11/24)
        self.assertGreater(result["forum_resample_ci"][1],11/24)

    def test_all_qrels(self):
        row = {"order":{k:["a","b"] for k in ALL}}
        v = measurement(row,{"a":1,"outside":1})["static"]
        self.assertEqual(v["recall@10"],.5)
        self.assertAlmostEqual(v["ndcg@10"],1/(1+1/1.584962500721156))
        self.assertEqual(measurement(row,{"outside":1})["static"]["ndcg@10"],0.)

    def test_qids_scoped_to_forum(self):
        row = dict(order={p:(["b","a"] if p=="context" else ["a","b"]) for p in ALL},
                   weights={p:[1.,2.,3.] for p in ALL},clipped_context=[])
        rows = {g+"/"+str(i):row for g in GROUPS for i in range(N)}
        truth = {k:{("a" if k.startswith(GROUPS[0]+"/") else "absent"):1} for k in rows}
        result, csv = summary(rows,truth)
        self.assertEqual(len(csv.splitlines()),649)
        self.assertEqual(result["overall"]["no_candidate"],11*N)
        self.assertEqual(result["overall"]["losses"],N)
        self.assertEqual(result["overall"]["top_lost"],N)
        self.assertFalse(result["primary"]["stable"])


if __name__ == "__main__":
    unittest.main()
