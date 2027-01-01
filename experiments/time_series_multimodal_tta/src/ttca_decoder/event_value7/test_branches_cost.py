import unittest
import numpy as np
from value_prospect import moved,movement,scaling
from value_revelation import reach,issue


class Costs(unittest.TestCase):
    def setUp(self):
        p=np.tile(np.array([[.999,.001],[.45,.55],[.49,.51]]),(3,1,1))
        self.z=dict(p=p,pred=p.argmax(2),off=p*0.,slope=p*0.+1.)
        self.plan=dict(request=np.array([False,True,True]),j=np.array([0,0,0]),
                       method='expected',rule='sqrt',signed=False)
        self.r=dict(base=p,opened=np.repeat((p[:,:,::-1])[:,:,None,:],2,axis=2),
            available=np.array([[True,True],[False,True],[True,True]]),count=np.full((3,3,2),.25))

    def test_fallback(self):
        z=self.z
        o=issue(z,self.r,self.plan)
        np.testing.assert_array_equal(o['p'][:,:2],z['p'][:,:2])
        self.assertTrue(np.all(o['p'][:,2]!=z['p'][:,2]))
        m=issue(z,self.r,self.plan,read=False)
        np.testing.assert_array_equal(m['p'],z['p'])
        np.testing.assert_array_equal(m['request'],o['request'])
        np.testing.assert_array_equal(m['observed'],o['observed'])

    def test_reach(self):
        np.testing.assert_array_equal(reach(self.z),[False,True,True])
        z=self.z
        rng=np.random.default_rng(2026)
        for i in range(240):
            delta=rng.uniform(-1.,1.,size=z['p'].shape)
            p=moved(z['p'],delta)
            np.testing.assert_array_equal(p.argmax(-1)[:,~reach(z)],z['pred'][:,~reach(z)])

    def test_gain_limit(self):
        p=self.z['p']
        for k in ['raw','sqrt','count']:
            d=movement(p,p[:,:,::-1],self.r['count'][:,:,0],k)
            self.assertLessEqual(np.ptp(d,axis=2).max(),2.+1.e-8)
            self.assertTrue(np.isfinite(d).all())
            np.testing.assert_array_equal(movement(p,p[:,:,::-1],np.zeros(p.shape[:2]),k),0.)
