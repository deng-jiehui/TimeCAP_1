"""Decisions under forced search, declined updates, content erasure, and identical scan budgets."""
import unittest
import numpy as np
import value_setread as a


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[8,7,6,5,4,3,2],[0,0,7,6,5,4,3],[0,9,2,1,3,2,1],[1,2,3,4,5,6,7.]])
        self.p=np.array([1,1,1,0],bool)
        self.b={k:[0,1]for k in (*a.REF,a.LITERAL)}
        self.tables={'a':[2,3,4],'b':[5,6]};self.matched={0:4,1:6}
        self.kind=['a','b','a','a','a','b','b']

    def make(self):return a.allocation(self.x,self.p,self.tables,self.b,self.matched,self.kind)

    def test_condition(self):
        q=self.make()
        np.testing.assert_array_equal(q[a.PRIMARY_Q],[0,-1,1,-1])
        np.testing.assert_array_equal(q[a.ON_FILE],[2,-1,5,-1])
        np.testing.assert_array_equal(q[a.ON_TOPIC],[4,-1,6,-1])
        np.testing.assert_array_equal(q[a.ON_DAY],[2,-1,4,-1])
        np.testing.assert_array_equal(q[a.MECHANICAL],[2,2,4,-1])
        np.testing.assert_array_equal(q[a.EVERY],[0,0,1,1])
        np.testing.assert_array_equal(q[a.COMMITTED],[0,0,1,-1])

    def test_no_opportunity(self):
        self.b[a.FIRST]=[]
        q=self.make()
        self.assertTrue((q[a.ON_TOPIC]>=0).any())
        for k in a.JOINT:self.assertTrue((q[a.SHARED+k]<0).all())

    def test_nothing_to_buy(self):
        self.b={k:[]for k in self.b}
        q=self.make()
        for k in q:
            if k!=a.MECHANICAL:self.assertTrue((q[k]<0).all())
        x=a.allocation(np.zeros((4,0)),self.p,{},self.b,{},[])
        for v in x.values():self.assertTrue((v<0).all())

    def test_unsupported_forced(self):
        self.x[0,2:]=0.
        q=self.make()
        self.assertLess(q[a.MECHANICAL][0],0)
        self.assertEqual(q[a.ON_FILE][0],2)

    def test_incorrect_channel(self):
        self.matched[0]=5
        with self.assertRaises(AssertionError):self.make()

    def test_no_purchase_can_change_nothing(self):
        shape=(3,4);p=np.tile([.6,.4],(*shape,1))
        z=dict(p=p,pred=p.argmax(-1),slope=np.ones_like(p),off=np.zeros_like(p))
        data=dict(x=np.zeros((4,0,2)),seen=np.empty((4,0),bool),times=np.arange(4))
        for v in (a.ALWAYS,a.REDACT,a.DELAY,a.PRIMARY_Q):
            u,_=a.prediction(z,np.full(4,-1,int),data,np.zeros((0,2)),v)
            np.testing.assert_array_equal(u['p'],p)
            self.assertFalse(np.any(u['asked']))
            self.assertFalse(np.any(u['observed']))

    def test_read_without_update(self):
        shape=(3,4);p=np.tile([.6,.4],(*shape,1))
        z=dict(p=p,pred=p.argmax(-1),slope=np.ones_like(p),off=np.zeros_like(p))
        shift=np.zeros((4,1,2));shift[1:]=[-.5,.5]
        g=dict(x=shift,seen=np.array([[False],[True],[True],[True]]),times=np.arange(4))
        q=np.array([0,-1,0,0])
        opt,_=a.prediction(z,q,g,np.zeros((1,2)),a.PRIMARY_Q)
        forced,_=a.prediction(z,q,g,np.zeros((1,2)),a.ALWAYS)
        redacted,_=a.prediction(z,q,g,np.ones((1,2)),a.REDACT)
        for d in (redacted,opt):
            np.testing.assert_array_equal(d['p'],p)
            np.testing.assert_array_equal(d['observed'][0],[False,False,True,True])
            np.testing.assert_array_equal(d['asked'][0],[True,False,True,True])
        self.assertEqual((forced['pred']!=z['pred']).sum(),6)


if __name__=='__main__':unittest.main()
