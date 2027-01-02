"""Synthetic invariance tests for historical contexts, query choice and evidence exchanges."""
from unittest import TestCase
import numpy as np
import value_linememo as memo
import value_linerequest as retrieval
import value_linevalue as order
import value_lineask as author
import value_linetriage as reader
import value_hitcontext as audit


class Context(TestCase):
    def test_trim(self):
        s='word '*110+' other '+' word'*110
        self.assertIn('other',memo.trim(s,'other'))
        self.assertLessEqual(len(memo.trim(s,'other')),memo.LIMITATION)

    def test_tie(self):
        q=[['event','warnings'],['dry','clear']]
        a,b=audit.hits('EVENT next day, dry later. EVENT.',q)
        self.assertEqual((a,b),(['event'],['dry']))

    def test_cohort(self):
        z=dict(y=np.array([0,1,1]),p=np.array([[[.4,.6],[.9,.1],[.42,.58]]]*3))
        r=dict(a=1,b=0,aim=0)
        inputs=[(0,1,3,'feed','same',1),(1,2,3,'feed','same',1),(2,3,1,'feed','same',1)]
        self.assertEqual([d[0]for d in memo.comparable(inputs,z,r)],[0,2])
        self.assertFalse(memo.comparable(inputs[1:],z,r))

    def test_outcomes(self):
        raw=dict(a_alternative='Heavy showers until morning.',a_original='Clouds give way to clear skies.')
        self.assertEqual(author.reply({},'a')[0],'declined_topic')
        self.assertEqual(author.reply(raw,'a')[0],'ok')
        self.assertEqual(author.reply(raw|dict(a_original='STOP'),'a')[0],'declined_phrase')
        self.assertEqual(author.reply(raw|dict(a_original=raw['a_alternative']),'a')[0],'identical')
        self.assertEqual(author.reply(raw|dict(a_original='No change since 2020.'),'a')[0],'invalid')

    def test_provenance(self):
        self.assertIn('withheld',author.record(dict(issuer='source',line='brief',term='q'),'withheld'))


class Reading(TestCase):
    def setUp(self):
        self.query=np.array([[[1.,0.],[0.,1.]]])
        self.bodies=np.array([[.9,.1],[.3,.8],[.4,.1]])
        self.u=np.array([1,10,20])
        self.loc,self.h=retrieval.search(self.bodies,self.u,self.query)

    def test_maxima(self):
        np.testing.assert_equal(self.loc,[[0,1]])
        np.testing.assert_equal(self.h[0],self.bodies[:2])

    def test_strict(self):
        for d in ([0,3,5],[-1,3,5],[1,3,order.MAXAGE+1]):
            with self.assertRaises(AssertionError):retrieval.search(self.bodies,np.array(d),self.query)

    def test_swap(self):
        d=dict(score=self.h[None],distinct=np.array([[2]]),scans=np.array([[6]]))
        self.assertAlmostEqual(order.contrast(d,order.OBJECTIVE).item(),.1)
        self.assertAlmostEqual(order.contrast(d,order.TARGET).item(),.8)
        self.assertAlmostEqual(order.contrast(d,order.COUNTER).item(),-.5)
        self.assertTrue(np.isnan(order.contrast(d|dict(scans=np.array([[0]])),order.OBJECTIVE).item()))
        self.assertTrue(np.isnan(order.contrast(d|dict(distinct=np.array([[1]])),order.SKIP).item()))

    def test_reinterpretation(self):
        d=dict(score=np.stack([self.h[0],self.h[0]])[None],distinct=np.array([[2,1]]),
               scans=np.array([[6,6]]),chosen=np.array([[[0,1],[2,2]]]))
        left,right=np.array([0]),np.array([1])
        v=reader.paired(d,left,left,None)
        np.testing.assert_equal(v,order.contrast(d,order.OBJECTIVE))
        u=reader.paired(d,right,left,(lambda i:self.bodies[i],self.query))
        self.assertAlmostEqual(u[0,0],.3)
        with self.assertRaises(AssertionError):reader.paired(d,left,np.array([-1]),None)

    def test_tied(self):
        d=dict(score=self.h[None],distinct=np.array([[2]]),scans=np.array([[6]]),
               chosen=np.array([[[0,1]]]))
        k=np.array([0])
        np.testing.assert_equal(reader.paired(d,k,k,None),order.contrast(d,order.OBJECTIVE))


class Budget(TestCase):
    def test_groups(self):
        self.assertEqual(len(set(reader.ARMS)),len(reader.ARMS))
        self.assertEqual(len(reader.pairs(reader.left())),44)

    def test_refusal(self):
        loc={k:i for i,k in enumerate(order.CHOICES)}
        loc['blind']=-1
        rows=[dict(b=0,a=1,indices=loc)]
        prices=np.zeros((3,len(loc)));prices[1,0]=1.
        prices[2,loc[order.SEMANTIC]]=3.
        f=order.rank(rows,np.zeros(3,int),np.ones(3,int),prices,np.ones_like(prices))
        np.testing.assert_equal(f[order.FULL],[-1,0,-1])
        np.testing.assert_equal(f[order.MUST],[0,0,0])
        np.testing.assert_equal(f[order.BROAD],[-1,-1,loc[order.SEMANTIC]])
        np.testing.assert_equal(f[order.PEER]>=0,[False,True,False])
        for g in order.MARGINAL['feedback']:np.testing.assert_equal(f[g],[-1,-1,-1])
        for g in order.MARGINAL['generated']:np.testing.assert_equal(f[g]>=0,[False,True,False])

    def test_imposed(self):
        loc={k:-1 for k in order.CHOICES}
        loc[order.AUTOMATIC]=0;loc[order.SEMANTIC]=1;loc[order.STATISTICAL]=2
        rows=[dict(a=0,b=1,indices=loc)]
        p=np.zeros((1,3))
        h=order.rank(rows,np.array([1]),np.array([0]),p,p)
        self.assertEqual(h[order.FULL][0],-1)
        self.assertEqual(h[order.MUST][0],-1)
        self.assertEqual(h[order.IMPOSE][0],0)

    def test_negative(self):
        a=np.zeros(3,int);s=np.empty((3,0))
        h=order.rank([],a,a,s,s)
        self.assertEqual(set(h),set(order.BUDGET))
        for v in h.values():np.testing.assert_equal(v,[-1]*3)


if __name__=='__main__':
    import unittest
    unittest.main()
