"""Causal input, parser, abstention and paired-credit regression tests on synthetic observations."""
import unittest
import numpy as np
from unittest.mock import patch
import value_waves as wave
import value_wavegain as odds
import value_spectra as sp
import value_crossquestion as cq
import value_hearing as h
import value_proceeds as b
import value_crossbid as c


def fixture(n):
    p=np.tile([.52,.48],(3,n,1))
    return dict(p=p,off=np.zeros_like(p),slope=np.ones_like(p),pred=np.zeros((3,n),int),
              times=np.arange(n)*86400,ix=np.arange(n),ids=np.arange(n))


class Chronology(unittest.TestCase):
    def test_within_issue(self):
        x=np.arange(48*3,dtype=float).reshape(3,24,2)
        before=wave.local(x)[:2].copy()
        x[2]*=100.
        np.testing.assert_array_equal(wave.local(x)[:2],before)
        self.assertEqual(wave.local(x)[0,0,2],1.)
        a=sp.shape(x)
        self.assertEqual(a.shape,(3,8,2))
        self.assertEqual(a[0,0,0],23.)
        self.assertEqual(a[0,-1,0],2.)

    def test_past_median(self):
        old=np.array([[1.,np.nan],[0.,np.nan],[np.nan,np.nan]])
        u,v=wave.filling(old,np.array([[np.nan,3.],[99.,2.]]))
        self.assertEqual(v.shape,(2,2))
        self.assertEqual(v[0,0],.5)
        self.assertEqual(u[-1,0],.5)
        self.assertEqual(u[-1,1],0.)

    def test_ignorance(self):
        old=np.full((28,1,2),np.nan);new=np.ones((3,1,2))
        v,pi,ok,n=wave.run_model(old,np.zeros((28,1),int),new,2,False)
        self.assertFalse(ok.any())
        self.assertEqual(n,0)
        self.assertTrue((v==.5).all())

    def test_odds_split(self):
        prior=np.array([.1,.75,.15])
        x=np.array([[[.25,.5,.25],[.02,.38,.60]]])
        rare=odds.partial(x,prior,'rare')
        np.testing.assert_allclose(rare[...,0],rare[...,2])
        np.testing.assert_allclose(rare+odds.partial(x,prior,'side'),odds.partial(x,prior,'all'))
        self.assertTrue(np.all(np.ptp(odds.bound(100.*rare),axis=-1)<=odds.BOUND+1.e-8))

    def test_repeated_column(self):
        x=np.arange(36.)[:,None]*np.array([1.,1.,-1.])
        ok=np.ones_like(x,bool)
        np.testing.assert_array_equal(sp.unique(x,ok),[0,2])
        ok[3,1]=False
        np.testing.assert_array_equal(sp.unique(x,ok),[0,1,2])

    def test_comparison(self):
        y=np.r_[np.zeros(16,int),np.ones(16,int)]
        a=dict(p=fixture(32)['p'][0],times=np.arange(32))
        x=np.column_stack((1.*y,-1.*y,np.zeros(32)))
        self.assertEqual([r['effect']for r in cq.difference(x,a,0,1,y)],[1.,-1.])
        a['times'][:]=1
        self.assertEqual(cq.difference(x,a,0,1,y),[])

    def test_pair_delta(self):
        t=h.pair_delta(np.array([1,0])[:,None],np.array([0,2])[:,None],3,np.ones((2,2)))
        np.testing.assert_array_equal(t[0,0],[.5,-.5,0.])
        np.testing.assert_array_equal(t[1,0],[-.5,0.,.5])

    def test_missing(self):
        r=np.array([[0,1],[2,3],[4,5.]])
        np.testing.assert_array_equal(b.read_at(r,np.array([1,-1,0])),[1.,0.,4.])
        np.testing.assert_array_equal(b.read_at(r,np.array([[-1,0],[1,0],[0,1]])),[[0,0],[3,2],[4,5]])

    def test_paid_without_result(self):
        z=fixture(5);d=dict(score=np.zeros((len(c.MODES),5,2,2)),observed=np.ones((5,2),bool))
        d['observed'][1,0]=False
        j=c.MODES.index(c.GUIDE);d['score'][j,:,0,1]=1.;d['score'][j,1]=0.
        fees=(np.array([1.,0.]),np.ones((2,2),bool))
        with patch.object(c,'load',return_value=(z,d)),patch.object(c,'eligible',return_value={'sample'}),\
             patch.object(c,'assessment',return_value=fees):
            idx=np.array([0,0,1,-1,0])
            actual=c.plan('sample','cal',force=idx)
            np.testing.assert_array_equal(actual['request'][0],[0,0,-1,-1,0])
            np.testing.assert_array_equal(actual['observed'][0],[1,0,0,0,1])
            np.testing.assert_array_equal(actual['pred'][0],[1,0,0,0,1])
            np.testing.assert_array_equal(actual['p'][:,1:4],z['p'][:,1:4])
            hidden=c.plan('sample','cal',force=idx,scene='mask')
            np.testing.assert_array_equal(actual['request'],hidden['request'])
            np.testing.assert_array_equal(hidden['p'],z['p'])
            prior=c.plan('sample','cal',force=idx,scene='prior')
            np.testing.assert_array_equal(prior['pred'][0],[0,0,0,0,1])

    def test_action_credit(self):
        z=fixture(4);answers=np.tile([-.5,.5],(4,2,1));answers[:,1]=0.
        scored=b.outcomes(z,np.ones(4,int),answers,np.ones((4,2),bool),np.ones(4,bool))
        self.assertGreater(scored[0,b.KEYS.index('g')],0.)
        self.assertEqual(scored[0,b.KEYS.index('fix')],4.)
        self.assertEqual(scored[1,b.KEYS.index('g')],0.)


if __name__=='__main__':unittest.main()
