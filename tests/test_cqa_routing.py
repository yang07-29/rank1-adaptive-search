"""Exhaustive small-instance checks for the weight-reassignment identity."""
import itertools
from pathlib import Path
from statistics import fmean
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from cqa_routing import decompose, reassign


class RoutingTest(unittest.TestCase):
    def test_three_by_three(self):
        m = np.array([[.3,.2,0.],[0.,.9,.8],[.5,0.,.7]])
        result = decompose(m,[.5]*3,[.7]*3)
        scores = [fmean(m[np.arange(3),v]) for v in itertools.permutations(range(3))]
        self.assertAlmostEqual(fmean(scores),result["uniform_reassignment"])
        self.assertAlmostEqual(result["assignment"]+result["weight_set"],result["context_minus_static"])
        self.assertAlmostEqual(result["excluding_diagonal"],.25)

    def test_all_same_columns(self):
        m = np.ones((4,4))*np.arange(4)[:,None]/4
        result = decompose(m,[0.]*4,[.5]*4)
        self.assertEqual(result["assignment"],0.)
        diag = reassign([m],result["context"],100)
        self.assertEqual(diag["fraction_at_least_actual"],1.)
        self.assertEqual(diag["reassignment_interval"],[.375,.375])

    def test_permutation_and_shape(self):
        m = np.eye(4)
        a=reassign([m,m],1.,4000)
        self.assertEqual(a,reassign([m,m],1.,4000))
        self.assertAlmostEqual(a["simulation_mean"],.25,delta=.015)
        with self.assertRaises(ValueError):
            decompose(m[:2],[.5]*2,[.5]*2)


if __name__=="__main__":
    unittest.main()
