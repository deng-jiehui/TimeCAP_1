"""Contract checks before a new-issue booking: first-arrival ties, no signal and costs."""
import unittest
import numpy as np
import value_issueground as a
import value_issuemenu as b
import value_issueread as m
import value_issuecost as c
import value_issuetrial as e
import value_issuemerge as g
from value_family import pairs
from collections import Counter


class IssueContracts(unittest.TestCase):
    def test_wild(self):
        self.assertEqual(a.broad('* | motion'),('wide','| motion'))
        self.assertEqual(a.broad('* | a')[0],'invalid')
        self.assertEqual(a.broad('* | x | y')[0],'invalid')
        self.assertEqual(b.keys('| motion'),(set(),{'motion'}))
        self.assertEqual(b.cue('wind wave | snow'),[('wave',1),('wind',1),('snow',-1)])
        self.assertEqual(b.cue(''),[])

    def test_order(self):
        self.assertEqual(b.index_(0,0,1,'supply',[('job',1)]),b.index_(0,1,0,'supply',[('job',-1)]))
        self.assertIsNone(b.index_(0,0,1,'supply',[]))
        self.assertIsNone(b.index_(0,0,1,'',[('job',1)]))
        with self.assertRaises(AssertionError):b.index_(0,0,1,'supply',[('job',1),('job',-1)])

    def test_absence(self):
        n,x=m.score(Counter({'sun':1}),['rain','hail'],[1,-1],2)
        self.assertEqual(n,0)
        self.assertTrue(np.isnan(x))
        n,x=m.score(Counter({'rain':2,'hail':1}),['rain','hail'],[1,-1],2)
        self.assertEqual(n,3)
        self.assertAlmostEqual(x,.5/np.sqrt(2))

    def test_fisher(self):
        p=np.full((100,2),.5);y=np.tile([1,0],50)
        old=y[:,None]*2.-1.
        z=np.array([[-1.],[1.],[np.nan]])
        for reverse in (False,True):
            signal,valid=m.direction(p,y,old*(-1 if reverse else 1),p[:3],z,[dict(a=0,b=1)])
            self.assertFalse(valid[2,0])
            np.testing.assert_equal(signal[2],0.)
            self.assertTrue((np.abs(signal)<=c.MAXIMUM).all())
            if reverse:np.testing.assert_equal(signal,0.)
            else:
                self.assertGreater(signal[1,0,1],0.)
                self.assertLess(signal[0,0,1],0.)

    def test_matched(self):
        fee=np.array([[1,3,1],[0,2,2],[0,1,2],[1,1,1]])
        score=np.array([[1,8,4],[6,0,0],[1,1,0],[1,2,2]])
        q=np.array([0,0,-1,0])
        v,ok=c.exact(q,fee,score,score,[1,2])
        np.testing.assert_equal(v,[2,0,-1,1])
        np.testing.assert_equal(ok,[True,False,False,True])

    def test_failed_deliveries(self):
        n=3
        zeros=np.zeros(n,dtype=int)
        book={k:zeros-1 for k in e.ASSIGN}|dict(matched=np.zeros(n,bool))
        z=dict(ids=zeros,ix=zeros,times=zeros+5,p=np.full((3,n,2),.5),pred=np.zeros((3,n),int),
               slope=np.ones((3,n,2)),off=np.zeros((3,n,2)))
        rows,menu=e.news('unit_dummy',z,book,c.CLOSE)
        for k in c.ARMS:
            ans,num,detail=e.serve('unit_dummy',z,book,rows[c.DIRECTION],k,menu)
            self.assertEqual(num['paid'],0)
            self.assertEqual(num['modified'],0)
            np.testing.assert_equal(ans['p'],z['p'])

    def test_time_replay(self):
        from unittest.mock import patch
        n=160;at=np.arange(n)*4
        z=dict(ids=np.arange(n),ix=np.arange(n),times=at,start=at+1,end=at+2,
               phase=(np.arange(n)>=96).astype(int),p=np.full((3,n,2),.5),
               pred=np.zeros((3,n),int),slope=np.ones((3,n,2)),off=np.zeros((3,n,2)),
               y=np.arange(n)%2)
        def prior(t,s):
            if s==c.TRAIN:return dict(ids=z['ids'][96:])
            return dict(times=np.array([at[-1]+4]))
        with patch.object(m,'combine',lambda t:z),patch.object(m,'prior',prior),patch.object(
            m,'menus',lambda:{'demo':dict(end=at[95]+2,form=[dict(a=0,b=1)])}):
            outcome=m.play('demo',z['y'][:,None].astype(float),c.DIRECTION)
            self.assertEqual(outcome['gain'].shape,(64,1))
            self.assertTrue(np.all(outcome['through']<at[96:]))

    def test_hypotheses(self):
        for f in (e.primary,e.further,g.primary):self.assertTrue(pairs(f()))
        self.assertTrue(set(g.arms()).isdisjoint({g.joint.MAIN,g.joint.PEER,g.joint.EQUAL,g.joint.MECHANICAL}))
        self.assertEqual(c.method(e.REDACT),e.BOTH)
        self.assertEqual(c.method(e.NO_PAY),e.FORCE)


if __name__=='__main__':unittest.main()
