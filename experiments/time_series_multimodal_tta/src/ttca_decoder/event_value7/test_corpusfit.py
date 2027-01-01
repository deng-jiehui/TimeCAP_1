import unittest
import numpy as np
from value_materialpair import combined
from value_corpusfit import aggregate,isolate,score,MAXIMUM,MINIMUM,PENALTY,regression,logits


class OneAnswer(unittest.TestCase):
    def test_only_unique_visible_content(self):
        vectors={'one':np.array([2.,3.,1.]),'two':np.array([1.,5.,4.]),'duplicate':np.array([2.,3.,1.])}
        a=aggregate(['one','two','one'],vectors)
        b=aggregate(['two','one','duplicate','two',''],vectors)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(a,[1.5,4.,2.5])
        self.assertIsNone(aggregate([],vectors))

    def test_exact_basis(self):
        r=np.random.default_rng(2026)
        for k in (2,3):
            x=r.normal(size=(34,17));c=np.ones((len(x),1))
            p=r.dirichlet(np.ones(k),len(x));y=r.integers(0,k,size=len(x))
            m=isolate(p,c,y,x)
            center=x.mean(0);u=x-center
            scale=np.sqrt(np.mean(np.square(u).sum(1)))
            beta=regression(u/scale,y,logits(p),PENALTY)/scale
            np.testing.assert_allclose(m[0],beta,atol=1.e-5)
            a=score(m,x,c,k)
            np.testing.assert_allclose(a[:3],score(m,x[:3],c[:3],k),rtol=0.,atol=1.e-13)
            self.assertLessEqual(abs(a).max(),MAXIMUM+1.e-12)
            np.testing.assert_allclose(a.sum(1),0.,atol=1.e-7)

    def test_fallback_and_indices(self):
        p=np.full((MINIMUM-1,2),.5);x=np.ones((len(p),12));c=x[:,:1];y=np.zeros(len(p),int)
        self.assertIsNone(isolate(p,c,y,x))
        self.assertFalse(score(None,x,c,2).any())
        a=np.ones((5,2,6))
        np.testing.assert_array_equal(combined(a,a),np.zeros((5,2,4)))
        a[:,:,[0,4,5]]+=.5
        np.testing.assert_array_equal(combined(a,np.ones_like(a))[0,0],[.5,.5,0.,0.])


if __name__=='__main__':unittest.main()
