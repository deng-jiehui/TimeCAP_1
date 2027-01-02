import unittest
import numpy as np
import value_daycontrast as d
import value_querysplit as s
import value_splitreview as r
from value_family import pairs
from value_offerspace import gram


class Split(unittest.TestCase):
    def test_relative(self):
        rng=np.random.default_rng(2)
        x=rng.normal(size=(6,8))
        z=x@x.T
        _,ix,n=d.layout([[0,1,2],[3],[4,5]])
        mean,within=d.residual(z,ix,n)
        mx=d.reduce(x,n)
        diff=x-mx[ix]
        np.testing.assert_allclose(mx@mx.T,mean,atol=1.e-10)
        np.testing.assert_allclose(diff@diff.T,within,atol=1.e-10)
        self.assertAlmostEqual(0.,within[3,3])

    def test_invariant_to_reversal(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(12,4))
        y=x.reshape(6,2,4)[:,::-1].reshape(12,4)
        for a in (1.,-1.):np.testing.assert_allclose(gram(x,a),gram(y,a))

    def test_no_influence_from_later_groups(self):
        rng=np.random.default_rng(6)
        x=rng.normal(size=(8,6))
        y=rng.normal(size=(4,4))
        _,ix,n=d.layout([[0,1],[2,3],[4,5],[6,7]])
        a=d.solve_blocks(x@x.T,y,ix,n,2)
        x[-2:]*=10.
        b=d.solve_blocks(x@x.T,y,ix,n,2)
        for k in a:np.testing.assert_allclose(a[k][:2],b[k][:2],atol=1.e-12)
        np.testing.assert_allclose(a['within'][:2].sum(0),0.,atol=1.e-10)

    def test_constant_payoff(self):
        _,ix,n=d.layout([[0,1],[2,3],[4,5]])
        k=np.ones((6,6))
        u=d.solve_blocks(k,np.ones((4,1)),ix,n,2)
        self.assertTrue((u['average']==1.).all())
        self.assertTrue((u['within']==0.).all())

    def test_chronology(self):
        fit=[dict(t='a',id=i,count=1,time=i,j=0)for i in (1,3,5)]
        a=d.plan(fit,np.array([2,4,6]),[(4,[[2]])])
        self.assertEqual(a[0]['train'],[[0]])
        with self.assertRaises(ValueError):d.plan(fit,np.array([2,4,6]),[(2,[[1]])])

    def test_claims(self):
        what={k for pair in pairs(r.effects())for k in pair}
        self.assertEqual(what,set((*r.METHODS,*r.HISTORY,*r.CONTROL,*r.APPEND)))

    def test_predecision(self):
        sizes=np.array([[.2,-.1,-.2],[-.3,-.3,.1]])
        q={k:sizes.copy()for k in s.OBSERVE}
        choices=[dict(j=1,benefit=-.1,checked=.3,verified=1,mode='previous_question'),
                 dict(j=4,benefit=.2,checked=.1,verified=1,mode='dynamic')]
        out=s.choose(q,[0,1],choices)
        self.assertEqual(out[s.DECISION].tolist(),[1,-1,4])
        self.assertEqual(out[s.STOP].tolist(),[-1,-1,-1])
        self.assertEqual(out[s.MATCH+s.FIXED].tolist(),[4,-1,4])
        for k in s.FORCED:np.testing.assert_array_equal(out[s.MATCH+k]>=0,out[s.DECISION]>=0)


if __name__=='__main__':unittest.main()
