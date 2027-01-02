import unittest
import numpy as np
from value_daystability import deviations,apply,EPSILON,REGULARIZATION,ZOOM


class Stability(unittest.TestCase):
    def test_mask_and_future(self):
        rng=np.random.default_rng(2026)
        a=rng.normal(size=(100,4));a[:,0]=1.
        x=rng.normal(size=(100,5))
        ok=rng.random(x.shape)>.1
        z=deviations(a[:60],a[60:],x,ok)
        self.assertFalse(z[~ok].any())
        for j in range(x.shape[1]):
            i=np.flatnonzero(ok[:60,j])
            y=a[i]
            coef=np.linalg.solve(y.T@y+np.diag([EPSILON]+[REGULARIZATION]*3),y.T@x[i,j])
            d=(x[:,j]-a@coef).clip(-ZOOM,ZOOM)
            np.testing.assert_allclose(z[ok[:,j],j],d[ok[:,j]])
        x[90:]+=300.
        x[~ok]=np.nan
        np.testing.assert_allclose(z[:90],deviations(a[:60],a[60:],x,ok)[:90])

    def test_mature(self):
        with self.assertRaises(AssertionError):
            apply(dict(end=np.array([2])),dict(times=np.array([2])),[[1]],[[1]])

    def test_future_labels_not_needed_and_no_reporting(self):
        i=np.arange(80)
        p=np.tile([.4,.6],(3,len(i),1))
        fit=dict(end=i+1,times=i,p=p,y=i%2)
        later=dict(times=i+84,p=p)
        x=np.c_[i,i%2]
        d,b,r=apply(fit,later,x,np.full(x.shape,np.nan))
        self.assertFalse(r.any())
        self.assertFalse(d.any())
        self.assertTrue(np.isfinite(b).all())


if __name__=='__main__':unittest.main()
