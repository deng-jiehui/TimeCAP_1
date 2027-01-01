"""Graded answer, response intervention, and stop tests."""
import unittest
import numpy as np
from value_readback import prior_values,channels,effect,convert
from value_readbid import order,measure,retain,estimate,reply,use
from value_readstudy import cases


class Assent(unittest.TestCase):
    def test_isolate_same_time(self):
        g=np.array([1.,2.,3.,np.nan,5.])[:,None,None]
        q=prior_values(g,np.array([1,2,2,3,4]))
        np.testing.assert_equal(q[:,0,0],[np.nan,1.,1.,3.,3.])

    def test_no_data_no_log_odds(self):
        p=np.full((5,2),.5)
        x=np.zeros((5,2))
        y=np.array([0,0,0,1,1])
        for name in ('signed','conditional'):
            self.assertFalse(effect(p,y,x,x+1.,name).any())

    def test_ordinal(self):
        x=np.array([[.05,.1,.35,.1,.15,.25]])
        np.testing.assert_allclose(channels(x,'ordinal'),[[.1,.4]])
        np.testing.assert_allclose(channels(x,'presence'),[[.15,.25]])

    def test_prior_only(self):
        a=np.array([[.8,.2],[.7,.3],[.4,.6]])
        z=dict(p=a[None],pred=np.array([[0,0,1]]))
        b=dict(estimate=(a,np.eye(2)[z['pred'][0]]),gain=np.zeros((3,2)))
        v,w=estimate(b,z)
        self.assertTrue(np.all(order(v,['x','y'],['x','y'])==-1))
        self.assertTrue(np.all(order(v,['x','y'],['y'],False)==1))
        self.assertTrue((w>0).all())

    def test_skips_preserve_forecasts(self):
        n=5;p=np.full((3,n,2),.5);p[:,:,1]=.6;p[:,:,0]=.4
        z=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p))
        key='conditional_now'
        d=dict(read=np.ones((n,2,6))/6,status=np.full((n,2),'search',dtype='U12'),
               observed=np.full((n,2),True))
        d[key]=np.zeros((n,2,2));d[key][:,:,0]=1.
        d['status'][1,1]='invalid';d['observed'][1:3,1]=False
        r=dict(gain=np.array([[.2,-.2]]),answer=np.ones((1,2,5)))
        q=use(z,d,r,(np.array([-1,1,1,1,0]),np.ones((n,1))))
        np.testing.assert_equal(q['p'][:,:4],p[:,:4])
        np.testing.assert_equal(q['observed'][0],[False,False,False,True,True])
        np.testing.assert_equal(q['request'][0],[-1,-1,1,1,0])
        self.assertTrue(np.all(q['step'][:,4]>0.))

    def test_before_cut(self):
        doc=dict(ts=9,cost=1)
        r=dict(cut=9,requests={'q':dict(receipt='r',lookup=['search'])},docs=dict(r=doc))
        with self.assertRaises(AssertionError):convert([r],[dict(r=[.4,.6])],['q'],2)
        labels=[k for k,d in cases()]
        self.assertEqual(len(set(labels)),len(labels))
