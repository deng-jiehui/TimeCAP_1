"""The second answer may only matter through information missing from the first one."""
import unittest
from value_wireread import np,MAXIMUM,TOL,MIN,extra,adjust,bound


class Innovation(unittest.TestCase):
    def test_shift_invariant(self):
        n=MIN+5;s=np.arange(2*n)
        x=np.column_stack([s*.1,s*.25-1.,s%2])
        ok=np.ones_like(x,bool)
        v,h=extra(x,ok,[0,0],[1,2],n)
        self.assertFalse(h[:,0].any())
        self.assertTrue(h[:,1].all())
        self.assertFalse(v[:,0].any())
        self.assertGreater(np.abs(v[:,1]).sum(),1.)
        u=x.copy();u[-1,:]=1000.
        changed,_=extra(u,ok,[0,0],[1,2],n)
        np.testing.assert_equal(changed[:-1],v[:-1])
        self.assertLessEqual(abs(changed).max(),2.)

    def test_bound(self):
        x=np.array([[0.,0.,0.],[-3.,1.,2.]])
        u=bound(x)
        self.assertAlmostEqual(np.abs(u).max(),MAXIMUM)
        np.testing.assert_allclose(u.sum(1),0.,atol=TOL)

    def test_shadow_answer_and_missing(self):
        rng=np.random.default_rng(2022)
        n=3*MIN;k=5
        a=rng.normal(size=(n,2));x=rng.normal(size=(k,2))
        y=(a[:,1]>0).astype(int)
        p=np.full((n,2),.5)
        forms=np.array([[0,-1],[1,-1],[0,1]])
        u,h=adjust(a,x,y,p,p[:k],forms)
        self.assertTrue(h.all())
        self.assertGreater(abs(u[:,2]-u[:,0]).max(),.05)
        x[0,1]=np.nan
        v,ok=adjust(a,x,y,p,p[:k],forms)
        np.testing.assert_equal(ok[0],[True,False,False])
        np.testing.assert_equal(v[:,0],u[:,0])
        np.testing.assert_equal(v[1:],u[1:])
        self.assertFalse(v[0,1:].any())


if __name__=='__main__':unittest.main()
