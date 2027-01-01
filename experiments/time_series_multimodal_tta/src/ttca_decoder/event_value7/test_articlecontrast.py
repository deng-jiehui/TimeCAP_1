import unittest
import numpy as np
from unittest.mock import patch
import value_articlecontrast as a
import value_contrastfeedback as f
import value_presswriter as w


class ArticleContrast(unittest.TestCase):
    def test_prevent_clock_replacement(self):
        records=[dict(at=0,time=1),dict(at=2,time=7)]
        d=dict(when=np.array([1,7]),first=np.array([0,1,1,2]),cut=np.array([2,3,9]))
        np.testing.assert_array_equal(a.guard(d,records),[1,7])
        with self.assertRaises(AssertionError):a.guard(d|dict(when=np.ones((2,5))),records)
        with self.assertRaises(AssertionError):a.guard(d|dict(cut=np.array([2,3,7])),records)
        with self.assertRaises(AssertionError):a.guard(d,[records[0],dict(at=2,time=6)])

    def test_no_calendar_trade(self):
        ptr=[0,2,2,3,6]
        gains=np.array([3.,-5.,4.,7.,8.,9.])
        np.testing.assert_allclose(a.centered(gains,ptr),[4,-4,0,-1,0,1])
        shift=np.repeat([0,7,2,-18],np.diff(ptr))
        np.testing.assert_allclose(a.centered(gains+shift,ptr),a.centered(gains,ptr))

    def test_identical_documents(self):
        p=np.tile([[.4,.6]],(32,1))
        y=np.arange(len(p))%2
        model=a.train(p,y,np.full((len(p),5),.3))
        self.assertIsNone(model)
        self.assertFalse(a.predict(model,p,np.ones((len(p),5))).any())

    def test_bounded_and_no_delivery_without_text(self):
        p=np.array([[.6,.4],[.3,.7]])
        x=np.array([[1000.],[np.nan]])
        d=a.predict((np.array([[1.,-1.]]),np.zeros((a.condition(p).shape[1],2))),p,x)
        np.testing.assert_allclose(d[0],[a.MAXIMUM,-a.MAXIMUM])
        self.assertFalse(d[1].any())

    def test_batches_pay_after_strict_maturity(self):
        days=np.arange(20)
        z=dict(times=days+5)
        bins=list(a.slices(a.TRAIN,z,days,days+5,dict(ends=np.arange(25))))
        self.assertEqual(len(bins),2)
        for prefix,items in bins:self.assertLess(max(prefix),min(z['times'][items]))

    def test_pairs_are_one_per_date_and_unordered_by_outcome(self):
        v=np.array([[1.,0.],[0.,1.],[1.,0.],[-1.,0.],[-1.,0.],[1.,0.]])
        q=list(f.pairs([0,2,3,5,6],v,[True]*4))
        self.assertEqual(q,[(0,0,1)])
        self.assertEqual(list(f.pairs([0,3,4],v,[False,True])),[])

    def test_reward_for_targeted_content(self):
        b=dict(ptr=np.array([0,2,3]))
        g=np.array([.1,-.2,.4])
        with patch.object(f,'gain',return_value=(g,np.zeros(3))):
            np.testing.assert_allclose(f.reward(b,a.HEAD),0.)
            np.testing.assert_allclose(f.reward(b,a.BODY),[.15,-.15,0.])

    def test_tie_latest_missing_exact_fallback(self):
        b=dict(ix=np.arange(3),issued=np.array([2,4,4,1]),owner=np.array([8,6,5,3]),
               doc=np.arange(4),ptr=np.array([0,3,3,4]))
        idx=f.order(b,np.zeros(4))
        np.testing.assert_array_equal(idx,[2,-1,3])
        np.testing.assert_allclose(f.take(np.array([3.,2.,1.,-2.]),idx),[1,0,-2])

    def test_no_ordinary_duplicate_influences_gradient(self):
        x=np.array([[1.,0.],[0.,1.]])
        g=np.array([.2,-.2])
        v=f.gradient(x,g,np.ones(2)/2)
        np.testing.assert_allclose(v,f.gradient(np.tile(x,(3,1)),np.tile(g,3),np.ones(6)/6))
        np.testing.assert_allclose(f.gradient(x,-g,np.ones(2)/2),-v)

    def test_no_identical_boilerplate(self):
        prefix='A ' * 100
        self.assertEqual(w.different(prefix,prefix),('',''))
        left,right=w.different(prefix+'rain',prefix+'wind',8)
        self.assertIn('rain',left)
        self.assertIn('wind',right)

    def test_same_example_different_advice(self):
        pair=dict(a='text one',b='text two',advantage=-.2,first=-.3,second=.1)
        arms=[w.advice([pair],s)for s in w.PLANS]
        self.assertTrue(all(v[:-1]==arms[0][:-1]for v in arms))
        self.assertIn('B. Overall A hurt',arms[0][-1])
        self.assertIn('withheld',arms[1][-1])
        self.assertIn('A. Overall A helped',arms[2][-1])

    def test_unambiguous_stop_keep(self):
        q=w.parse('regional heavy storm')
        self.assertEqual(q['status'],w.READY)
        self.assertEqual(w.parse('KEEP',q)['query'],q['query'])
        self.assertNotEqual(w.parse('KEEP extra terms',q)['status'],w.READY)
        self.assertNotEqual(w.parse('new event in 2020',q)['status'],w.READY)
        self.assertEqual(w.parse('STOP')['status'],w.IDLE)


if __name__=='__main__':unittest.main()
