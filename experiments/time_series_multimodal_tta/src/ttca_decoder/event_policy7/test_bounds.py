"""Exhaustive small examples for bounds that do not require outcomes."""
from itertools import product
import unittest
import numpy as np
from prediction_bounds import extrema,bound


def binary_f1(pred,truth):
    return 2*(pred&truth).sum(-1)/np.maximum(1,pred.sum()+truth.sum(-1))


class TestBounds(unittest.TestCase):
    def test_counts_against_every_binary_assignment(self):
        for n in range(1,6):
            all_rows=np.array(list(product((False,True),repeat=n)))
            scores=[binary_f1(row,all_rows) for row in all_rows]
            for i,x in enumerate(all_rows):
                for j,y in enumerate(all_rows):
                    diff=scores[i]-scores[j]
                    np.testing.assert_allclose(extrema(x,y),(diff.min(),diff.max()),atol=1e-14)

    def test_multiclass_coverage_and_symmetry(self):
        rng=np.random.default_rng(2026)
        k=3
        all_rows=np.array(list(product(range(k),repeat=5)))
        def mean_f1(a):
            return np.mean([binary_f1(p==c,all_rows==c) for p in a for c in range(k)],axis=0)
        for _ in range(20):
            a,b=rng.integers(0,k,size=(2,3,5))
            limits=bound(a,b,k)
            reverse=bound(b,a,k)
            diff=mean_f1(a)-mean_f1(b)
            self.assertGreaterEqual(diff.min()+1.e-14,limits["lower"])
            self.assertLessEqual(diff.max()-1.e-14,limits["upper"])
            self.assertAlmostEqual(limits["upper"],-reverse["lower"])
            self.assertEqual(bound(a,a,k)["upper"],0.)
            self.assertEqual(bound(a,a,k)["vote_changes"],0)
