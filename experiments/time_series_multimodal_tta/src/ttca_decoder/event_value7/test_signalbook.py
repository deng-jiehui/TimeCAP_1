"""Tests of causal supply, receipt charges and the no-purchase action."""
from unittest import TestCase
import value_signaltrial as q
from value_signalbook import fields
import numpy as np


class Signals(TestCase):
    def setUp(self):
        n,m=80,3
        self.n=n
        self.m=m
        self.z=dict(ids=np.arange(n),end=np.arange(n),p=np.full((3,n,2),.5),y=np.arange(n)%2)
        self.next=dict(ids=n+np.arange(m),times=n+np.arange(m),p=np.full((3,m,2),.5))

    def test_charge(self):
        v=np.int64(2**56-1)
        big=np.full((2,3,1),v)
        big[1,2,0]-=1
        a=dict(x=np.arange(6).reshape(2,3,1),times=np.array([20,40]),when=np.array([[15,15,14],[35,35,35]]),
                names=['A','B','C'],span=big,quantity=['hours'],central=[True,False,False])
        d=list(fields(a,[0,1],'provider'))
        for meta,x,when,cost in d:
            np.testing.assert_equal(cost,[1,1])
        np.testing.assert_equal(d[-2][1],[.5,3.5])
        np.testing.assert_equal(d[-1][1],[.5,.5])
        self.assertEqual(d[0][0]['role'],q.CENTRE)
        self.assertEqual(d[-1][0]['role'],q.MAIN)

    def test_cutoff(self):
        a=dict(x=np.ones((1,1,1)),times=np.array([20]),when=np.array([[20]]),
                names=['A'],span=np.ones((1,1,1)),quantity=['hours'],central=[False])
        with self.assertRaises(AssertionError):list(fields(a,[0],'name'))

    def test_order(self):
        md=[dict(service=q.TICK),dict(service='second')]
        x=np.array([[0.,0.],[.2,.4],[.3,.1]])
        s=q.decide(md,x,np.ones_like(x))
        np.testing.assert_equal(s['all'],[-1,1,0])
        np.testing.assert_equal(s['quotes'],[-1,0,0])
        np.testing.assert_equal(s['prior'],[-1,1,1])
        np.testing.assert_equal(s['forced'],[0,1,0])
        for k in ('blank',q.OLDER,q.OLD,q.REPLICA):np.testing.assert_equal(s[k],s['all'])
        for k in ('quotes_hour','quotes_day','quotes_twin'):np.testing.assert_equal(s[k],s['quotes'])

    def test_null(self):
        for arr in q.decide([],np.empty((2,0)),np.empty((2,0))).values():
            np.testing.assert_equal(arr,[-1,-1])

    def test_missing_and_impulse(self):
        x=self.z['y'].astype(float)[:,None]
        y=np.array([[1.],[0.],[np.nan]])
        d=q.forecast_panel(self.z,self.next,x,y)
        self.assertGreater(d['shift'][0,0,1],0)
        self.assertLess(d['shift'][1,0,1],0)
        self.assertLessEqual(abs(d['shift']).max(),q.MAXIMUM)
        self.assertFalse(d['hit'][2,0])
        np.testing.assert_equal(d['shift'][2],0.)
        alt=q.forecast_panel(self.z,self.next,x,y,np.zeros(y.shape,bool))
        np.testing.assert_equal(alt['shift'],0.)

    def test_no_recent(self):
        earlier=np.arange(self.n)[:,None].astype(float)
        later=np.arange(self.m)[:,None].astype(float)
        x=self.next|dict(times=np.array([self.n-1]*self.m))
        with self.assertRaises(AssertionError):q.forecast_panel(self.z,x,earlier,later)

    def test_no_future(self):
        earlier=(self.z['y']*1.)[:,None];later=np.array([[1.],[0.],[0.]])
        d=q.forecast_panel(self.z,self.next,earlier,later)
        later[1:]=1.e5
        h=q.forecast_panel(self.z,self.next,earlier,later)
        np.testing.assert_equal(d['shift'][0],h['shift'][0])
        np.testing.assert_equal(d['coefficient'],h['coefficient'])

    def test_hypotheses(self):
        self.assertGreater(len(q.pairs(q.contrasts())),10)


if __name__=='__main__':
    import unittest
    unittest.main()
