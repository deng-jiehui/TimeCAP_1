import unittest
import numpy as np
from value_confirmation import revise,cost,orientation,orthogonal,condition
from value_blocknull import blocks,metrics
from value_follow import distinct


class SecondRead(unittest.TestCase):
    def test_cost_needs_all_past_periods(self):
        def item(v):
            return dict(reports={'1':dict(domestic=dict(beta=[[.2]],
                modes=dict(confirm=dict(n=10,f1=v,proper=.3,improved=2,harmed=1))))})
        r=[item(.1),item(-.01)]
        self.assertIsNone(cost(r,1,'confirm','common'))
        self.assertIsNone(cost(r,1,'confirm','independent'))
        self.assertIsNone(cost(r,0,'confirm','proper'))
        self.assertEqual(cost(r,1,'confirm','proper')['value'],.03)
        self.assertEqual(cost(r,1,'confirm','fixes')['value'],.1)

    def test_receipt_distinct(self):
        rows=dict(issuer=np.array(list('aabbc')),key=np.array(list('abacd')),body=np.array(list('abcad')))
        np.testing.assert_array_equal(distinct(rows,np.zeros(6,int),np.arange(-1,5)),[0,0,0,0,0,1])

    def test_exact_fallback(self):
        p=np.tile([.53,.47],(3,4,1))
        a=np.tile([-.1,.1],(4,1)); q=condition(p,a)
        b=a*np.array([-1.,1.,0.,-1.])[:,None]; ok=np.arange(4)<3
        self.assertLess(orientation(p,q,b)[0],0.)
        beta=orthogonal(a,b,ok)
        x=revise(p,a,b,ok,beta,'confirm')
        np.testing.assert_array_equal(x[:,0],p[:,0])
        np.testing.assert_array_equal(x[:,1:],q[:,1:])
        x=revise(p,a,b,ok,beta,'reconsider')
        np.testing.assert_array_equal(x[:,0],condition(p,b)[:,0])
        for mode in ('pool','complete','confirm','reconsider'):
            x=revise(p,a,b,ok,beta,mode)
            np.testing.assert_array_equal(x[:,2:],q[:,2:])
            np.testing.assert_allclose(x.sum(-1),1.)

    def test_time_blocks(self):
        x=blocks(np.random.default_rng(2026),17,5,4,7)
        self.assertEqual(x.shape,(7,17))
        self.assertTrue(((x>=0)&(x<5)).all())
        np.testing.assert_array_equal((x[:,1::4]-x[:,0:16:4])%5,1)
        y=np.array([1,0,0,1])
        a=np.tile(y,(2,3,1))
        q=np.eye(2)[a]
        np.testing.assert_allclose(metrics(y,a,q),np.tile([1.,1.,0.,1.,1.],(2,1)))
