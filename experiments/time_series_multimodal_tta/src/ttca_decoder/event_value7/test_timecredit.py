import unittest
import numpy as np
from value_robust import trace,modify,condition
from value_timecredit import feasible


class Direction(unittest.TestCase):
    def setUp(self):
        self.p=np.tile([.7,.3],(3,4,1))
        self.z=dict(p=self.p,off=np.zeros_like(self.p),slope=np.ones_like(self.p),pred=self.p.argmax(-1))
        self.x=np.array([[.1,-.1],[-.8,.8],[-.1,.1],[.4,-.4]])[:,None]
        self.valid=np.array([[1],[1],[0],[1]],bool)
        self.y=np.array([0,1,0,1])

    def test_signed_credits(self):
        h=trace(self.z,self.x,self.y,self.valid)
        for name in ('positive','center'):
            np.testing.assert_allclose(h[name].sum((-2,-1)),h['full'])
        a=self.x.copy()
        a[2]=40.
        b=trace(self.z,a,self.y,self.valid)
        for k in h:np.testing.assert_array_equal(h[k],b[k])

    def test_derivative(self):
        h=trace(self.z,self.x,self.y,self.valid)
        scores=[]
        for scale in (1.e-6,-1.e-6):
            dist=condition(self.p,self.x[:,0]*self.valid*scale)
            scores.append(np.sum(np.log(dist[0,np.arange(len(self.y)),self.y])))
        np.testing.assert_allclose((scores[0]-scores[1])/2.e-6,h['full'],atol=1.e-8)

    def test_no_qualified_answer(self):
        g=np.zeros((2,2))
        self.assertFalse(feasible(self.z,self.x[:,0],g,'full').any())
        self.assertTrue(feasible(self.z,self.x[:,0],g+1.,'full').all())
        for kind in ('full','center','positive'):
            u=modify(self.p[0],self.x[:,0],g,kind)
            np.testing.assert_array_equal(condition(self.p,u),self.p)
            np.testing.assert_array_equal(modify(self.p[0],self.x[:,0],g+1.,kind),self.x[:,0])
