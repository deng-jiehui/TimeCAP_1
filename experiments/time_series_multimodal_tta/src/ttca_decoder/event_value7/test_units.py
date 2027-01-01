"""Check measurement restitution, no-action identity, and page-level likelihood fitting."""
import unittest
from value_react import np,temperature,calibrated,respond,SAME,RATIO,MAXIMUM,logits
from value_pagefit import gain,limit,RIDGE,CLIP,softmax,separate


class UnitTests(unittest.TestCase):
    def test_temperature_without_evidence(self):
        p=np.tile([.99,.01],(48,1));y=np.tile([0,1,1,0],12)
        b=temperature(p,y)
        self.assertTrue(0.<b<.8)
        self.assertEqual(temperature(p,y*0),1.)
        u=calibrated(p,b)
        np.testing.assert_allclose(softmax(logits(u)/b,axis=-1),p)

    def test_silent(self):
        x=np.arange(100)[:,None];p=np.tile([.7,.3],(100,1));y=(x[:,0]>=50).astype(int)
        for b in (.31,1.):
            z,ok=respond(p,y,x,p,np.full(x.shape,np.nan),b,RATIO)
            self.assertFalse(ok.any());self.assertTrue((z==0.).all())
            z,ok=respond(p,y,x,p,x,b,RATIO)
            self.assertLessEqual(np.abs(z).max()*b,MAXIMUM+1.e-8)

    def test_first_order_condition(self):
        rng=np.random.default_rng(2026)
        for k in [2,3]:
            x=rng.normal(size=(100,8))
            y=rng.integers(k,size=len(x))
            q=logits(rng.uniform(.1,1.,size=(len(x),k)))
            coef=gain(x,y,q)
            u=softmax(q+x@coef,axis=-1)
            err=x.T@(u-np.eye(k)[y])+RIDGE*coef
            self.assertLess(np.linalg.norm(err)/RIDGE,1.e-4)
            self.assertLessEqual(abs(limit((x@coef)*100.)).max(),CLIP+1.e-8)

    def test_no_overlapping_outcomes(self):
        clock=np.arange(10)
        separate([1,2],[4,5],clock+1,clock)
        with self.assertRaises(AssertionError):separate([1,2],[3,4],clock+1,clock)
