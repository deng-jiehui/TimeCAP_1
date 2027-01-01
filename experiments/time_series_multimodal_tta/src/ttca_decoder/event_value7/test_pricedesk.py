"""Check chronology, exact queries, empty decisions and displayed returns."""
import unittest
from unittest.mock import patch
import numpy as np
import value_pricedesk as a
import value_wager as b
import value_briefdesk as d
import value_marketlink as l
import value_measurement as m
import value_waiter as v
import value_reconsiderseq as r
import value_renewseq as q


class Witness(unittest.TestCase):
    def test_change_uses_two_values(self):
        x=np.array([[np.nan,2.,7.,np.nan],[np.nan,3.,np.nan,4.],
                    [1.,np.nan,np.nan,np.nan],[np.nan]*4])
        np.testing.assert_allclose(a.summarize(x,'change'),[5.,1.,np.nan,np.nan])
        np.testing.assert_allclose(a.summarize(x,'last'),[7.,4.,1.,np.nan])
        np.testing.assert_allclose(a.summarize(x,'maximum'),[7.,4.,1.,np.nan])
        np.testing.assert_allclose(a.summarize(x,'minimum'),[2.,3.,1.,np.nan])
        np.testing.assert_allclose(a.summarize(x,'mean'),[4.5,3.5,1.,np.nan])

    def test_matching_clock(self):
        i,ok=a.mapping(np.array([3,5,8]),np.array([0,3,4,7,8,9]))
        np.testing.assert_array_equal(ok,[False,True,False,False,True,False])
        np.testing.assert_array_equal(i[ok],[0,2])

    def test_late_source(self):
        x=np.ones((3,1))
        a.check(x,x,x,x,np.full(3,2))
        with self.assertRaises(AssertionError):a.check(x,x,x,x,np.ones(3))
        with self.assertRaises(AssertionError):a.check(x,x,x,x*0,np.full(3,2))

    def test_online_guards(self):
        times=np.arange(150)
        z=dict(times=times,end=times+6,first=80)
        frames=list(b.frames(z,times))
        self.assertEqual({n for n,_,_ in frames},{0,1})
        for n,h,now in frames:
            self.assertLess(z['end'][h].max(),times[now].min())
            if n==0:self.assertLess(z['end'][now].max(),times[80])

    def test_coverage(self):
        meta=[dict(source=p,field=f)for p,f in zip('aaabb','11212')]
        self.assertEqual(d.unique(range(5),meta,4,2),[0,2,3,4])
        self.assertEqual(d.unique(range(5),meta,4,1),[0,3])

    def test_no_match(self):
        meta=[dict(source='EWJ',title='Japan',family='fund',window=w)for w in (30,60)]
        self.assertEqual(l.restrict(meta,'EWJ trade last 30 min'),[0])
        self.assertEqual(l.restrict(meta,'EWJ trade last 60 minutes'),[1])
        self.assertEqual(l.restrict(meta,'VXX trade last 60 minutes'),[])
        self.assertEqual(l.restrict(meta,'KJFK EWJ'),[])

    def test_pre_query_stops(self):
        c=dict(p=np.array([[.2,.8],[.3,.7]]),meta=[{},{}])
        s=np.array([[0.,0.],[.3,.3]])
        self.assertEqual(m.choices(c,s,[]).tolist(),[-1,-1])
        self.assertEqual(m.choices(c,s,[(1,0,1),(0,0,1)]).tolist(),[-1,0])

    def test_prior_repeated_stamp(self):
        c=dict(z=dict(times=np.array([3,3,5,8,8])),h=dict(readings=np.array([[7.]])))
        a=dict(x=np.arange(5)[:,None])
        self.assertEqual(v.previous(c,a)['x'].ravel().tolist(),[7.,7.,1.,2.,2.])

    def test_no_unpaid_answer(self):
        y=np.arange(100)%2
        c=dict(p=np.tile([.6,.4],(3,1)),meta=[{},{}],h=dict(truth=y,pre=np.tile([.6,.4],(100,1)),
               readings=np.column_stack([y,y])))
        a=dict(x=np.array([[0.,1.],[1.,0.],[0.,1.]]))
        u,ok=v.gather(c,a,[np.array([-1,0,1])])
        self.assertEqual(ok.tolist(),[[False,False],[True,False],[False,True]])
        self.assertTrue(np.max(abs(u))<=b.MAXIMUM+1.e-10)
        self.assertTrue((u[~ok]==0.).all())

    def test_search_vs_post_refusal(self):
        p=np.tile([.55,.45],(3,4,1))
        z=dict(p=p,pred=p.argmax(-1),off=0.,slope=1.)
        c=dict(z=z,meta=[{}],credit={},w=None)
        a=dict(x=np.ones((4,1)),bill=np.array([[0],[0],[2],[2]]),n=np.ones((4,1)))
        move=np.tile([-.2,.2],(4,1,1));flags=np.ones((4,1),bool)
        args=c,a,np.array([-1,0,0,0]),(move,flags)
        with patch.object(v,'post_value',return_value=np.array([0.,0.,0.,1.])):
            pred,record=v.readout(*args)
            silent,_=v.readout(*args,rule=v.SILENT)
        self.assertEqual([record[k]for k in ('no_request','miss','decline','changed')],[1]*4)
        self.assertEqual(pred['pred'].tolist(),[[0,0,0,1]]*3)
        np.testing.assert_array_equal(silent['p'],p)
        np.testing.assert_array_equal(pred['observed'],silent['observed'])

    def test_no_conflation(self):
        field=dict(source='KJFK',service='forecast',window=24,summary='last',family='existing')
        meta=[dict(field,field=f)for f in ('pop','snow')]
        with patch.object(r,'catalogue',return_value=(meta,)):
            r.lookup.cache_clear()
            self.assertEqual(r.address('_','KJFK-pop LAST 24 steps'),0)
            self.assertEqual(r.address('_','KJFK snow last 24 steps'),1)
            for bad in ('KJFK rain last 24 steps','KJFK pop maximum 24 steps','KEWR pop last 24 steps'):
                self.assertEqual(r.address('_',bad),-1)
            r.lookup.cache_clear()

    def test_abstention_is_explicit(self):
        s=np.array([[1.,1.],[.5,.1],[0.,0.]])
        allowed=np.array([[False,False],[False,True],[True,True]])
        self.assertEqual(q.first(s,allowed).tolist(),[-1,1,-1])


if __name__=='__main__':unittest.main()
