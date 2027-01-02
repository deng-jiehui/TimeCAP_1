"""Availability-only resolution, no feedback from the predicted date, same set of markers."""
import unittest
import numpy as np
import value_gaugetape as m
import value_gaugeread as u
import value_gaugeupdate as g


class Matched(unittest.TestCase):
    def test_sparse(self):
        a=np.ones((4,60),bool);a[2,4:55]=False
        flags,axis=m.shared(a,np.ones(4,bool),np.ones(60,bool))
        np.testing.assert_equal(flags,[1,1,0,1])
        self.assertTrue(axis.all())
        flags,axis=m.shared(a,np.array([0,0,0,1],bool),np.ones(60,bool))
        self.assertFalse(flags.any()or axis.any())

    def test_exclude(self):
        r=np.array([[1,0,2],[1,0,2],[1,0,2]])
        q=np.array([[2,1,0],[2,0,1],[0,1,2]])
        flag=np.array([[[1,1,1],[0,1,1],[1,0,1]],[[0,1,0],[1,1,1],[1,1,1]]],bool)
        a,b=u.match_support(flag,r,q)
        np.testing.assert_equal(a,[[1,1,0],[-1,1,1]])
        np.testing.assert_equal(b,[[2,2,2],[-1,2,0]])
        self.assertIsNone(u.case(dict(blocked=True)))
        self.assertIsNone(u.case(None))
        with self.assertRaises(AssertionError):u.key(0,(0,1,2),(0,1,3))

    def test_identity(self):
        rng=np.random.default_rng(2026)
        n=100;k=6
        p=rng.dirichlet(np.ones(3),n);y=rng.integers(0,3,n)
        samples=rng.normal(size=(n,4,2));samples[-1]=np.nan
        a={u.TRAINED:samples[:-k]};b={u.TRAINED:samples[-k:]}
        def fit():return u.forecast(p[:-k],y[:-k],a,p[-k:],b,(u.FOCUS,u.RESIDUAL))
        v=fit()
        d,ok=u.infer(p[:-k],y[:-k],samples[:-k,:,0],p[-k:],samples[-k:,:,0])
        np.testing.assert_allclose(v[u.FOCUS][0],d,atol=1.e-13)
        np.testing.assert_equal(v[u.FOCUS][1],ok)
        self.assertFalse(v[u.RESIDUAL][0][-1].any())
        self.assertGreater(np.max(abs(d-v[u.RESIDUAL][0])),1.e-6)
        samples[-3:-1]=1.e8
        np.testing.assert_equal(v[u.RESIDUAL][0][:-3],fit()[u.RESIDUAL][0][:-3])
        self.assertLessEqual(np.max(abs(fit()[u.RESIDUAL][0])),u.MAXIMUM+1.e-12)

    def test_response(self):
        self.assertEqual(g.credit([dict(used=0)]),[])
        d=dict(loss=.1,extra=.03,net=-1,received=8,as_requested=4,used=6,n=10)
        x=g.credit([d])
        np.testing.assert_allclose(x,[10.,3.,-1.,40.])
        self.assertEqual(g.values(x,g.HIDDEN),'[withheld]')
        self.assertEqual(g.rotate([0,1,2,3],g.MOVED),[2,3,0,1])
        self.assertEqual(g.rotate([0,1,2,3],g.PAID),[0,1,2,3])


if __name__=='__main__':unittest.main()
