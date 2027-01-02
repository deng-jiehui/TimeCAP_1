"""Tests of chronological fitting, invariance to copied reports, and the strict date exclusion."""
from value_daybench import (np,SEED,MIN,exposure,fit_response,correction,bounded,MAXIMUM,RIDGE,
        solve_slope,features,SEMANTIC,COMBINED,READING,QUALIFIED,ALL)
import unittest


class Conditional(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(SEED)
        for n,k in ((4,30),(50,8)):
            a=rng.normal(size=(n,k));b=rng.normal(size=(n,2));w=rng.uniform(.1,1.,size=n)
            x=solve_slope(a,b,w)
            np.testing.assert_allclose((a.T*w)@(a@x-b)+RIDGE*x,0.,atol=1.e-10)

    def test_direction(self):
        n=4*MIN
        label=np.arange(n)%2
        z=dict(p=np.full((3,n,2),.5),y=label,times=np.arange(n),end=np.arange(n)+2)
        x=np.eye(2)[label][:,None,:]
        ok=np.ones((n,1),bool)
        model=fit_response(z,[x],ok.astype(float))
        future=dict(p=z['p'],times=z['times']+2*n)
        move=correction(model,future,[x],ok)
        np.testing.assert_equal(move.argmax(-1)[:,0],label)
        self.assertLessEqual(np.max(np.abs(move)),MAXIMUM+1.e-9)
        with self.assertRaises(AssertionError):correction(model,z,[x],ok)
        np.testing.assert_equal(correction(model,future,[x],~ok),0.)
        w=exposure(np.full((n,3),'duplicate',dtype='U9'))
        other=fit_response(z,[np.repeat(x,3,axis=1)],w)
        np.testing.assert_allclose(correction(other,future,[x],ok),move)
        weak=fit_response(z,[x],np.zeros_like(ok,float))
        np.testing.assert_equal(correction(weak,future,[x],ok),0.)
        flat=fit_response(z,[x*0],ok.astype(float))
        np.testing.assert_equal(correction(flat,future,[x],ok),0.)

    def test_diagnostics(self):
        h=dict(match=np.array([[-1,1,2]]),rating=np.eye(6)[[0,0,5]][None],key=np.array([['','a','b']]))
        h['rating'][0,0]=0
        for m in (READING,SEMANTIC,COMBINED):
            _,ok,key=features(h,None,m)
            np.testing.assert_equal(ok,[[False,True,False]])
            np.testing.assert_equal(key!='',ok)
        for m in (ALL,QUALIFIED):
            _,ok,key=features(h,None,m)
            np.testing.assert_equal(ok,[[False,True,True]])
            np.testing.assert_equal(key!='',ok)


if __name__=='__main__':unittest.main()
