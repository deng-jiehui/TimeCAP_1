import unittest
import numpy as np
from value_formula import run
from value_bundles import units,QUOTE,PATH
from value_compendium import audit_times
from value_assimilate import normal,fit_step,residual,direct,shift
from value_tariff import predictions,advantages
from value_recipe_trial import apply


class QueryLanguage(unittest.TestCase):
    def setUp(self):
        self.x=dict(a=np.array([[.5,.8],[.6,.7],[1.,1.]]),
                    b=np.array([[.2,.3],[np.nan,.6],[.2,.3]]))
        self.mask=np.array([[1,1],[0,1],[0,0]],bool)

    def test_only_aggregates(self):
        self.assertEqual(run('a-b',self.x,self.mask)[0],'vector')
        for term in ('a.__class__','__import__("os")','first(a[0])','a**5','a; last(b)','exec(a)',
                'first(a) if a else last(b)','mean(a, b)','2.0','not_here + 2','last(a) > 0'):
            self.assertEqual(run(term,self.x,self.mask),('format',None))
        self.assertEqual(run(' STOP ',self.x,self.mask),('stop',None))

    def test_time_and_missing(self):
        def read(s):return run(s,self.x,self.mask)[1]
        np.testing.assert_allclose(read('change(a)'),[.3,0.,np.nan])
        np.testing.assert_allclose(read('sum(a)'),[1.3,.7,np.nan])
        np.testing.assert_allclose(read('sum(a * (1 - fill(b,0)))'),[.96,.28,np.nan])
        self.assertTrue(np.isnan(read('mean(a/(b-b))')).all())

    def test_no_zero_timestamp_with_evidence(self):
        z=dict(times=np.array([0,3,5]),source=np.array(['support','fit','fit']))
        audit_times(z,np.array([[0,0,4]]),np.array([['','','r']]))
        for x in ([0,0,5],[0,3,4],[1,1,1]):
            with self.assertRaises(AssertionError):audit_times(z,np.array([x]),np.array([['','','r']]))
        with self.assertRaises(AssertionError):audit_times(z,np.array([[0,0,0]]),np.array([['r','','']]))

    def test_quote_fields(self):
        rec=dict(channel=QUOTE,body='Series\n'+'\n'.join(k+' = 1 2 -'for k in PATH))
        for key,value in units(rec).items():np.testing.assert_allclose(value,[1.,2.,np.nan])


class Settlement(unittest.TestCase):
    def test_future_does_not_change_earlier_readings(self):
        past=np.arange(70.).reshape(35,2)
        u=np.array([[np.nan,12.],[31.,28.]])
        a,b=normal(past,u)
        c,d=normal(past,np.vstack((u,[-100,9000])))
        np.testing.assert_array_equal(a,c[:-1])
        np.testing.assert_array_equal(b,d[:-1])
        self.assertFalse(b[-2,0])
        self.assertEqual(a[-2,0],0.)

    def test_fit_and_unknown(self):
        old=np.arange(80.)[:,None]
        z,ok=normal(old,np.array([[1.],[79.],[np.nan]]))
        p=np.full((80,2),.5)
        x=residual(p,p[:3],z,ok)
        y=(old[:,0]>40).astype(int)
        coef=fit_step(p,x[:80],y)
        v=shift(x[80:],coef)
        self.assertTrue(v[0,0,0]>v[1,0,0])
        self.assertEqual(float(abs(v[2]).max()),0.)
        ans=direct(z[:80],z[80:],y,2,ok)
        np.testing.assert_allclose(ans.sum(-1),1.)
        self.assertGreater(ans[0,0,0],ans[1,0,0])

    def test_missing_and_refusal(self):
        p=np.tile([.6,.4],(3,4,1))
        z=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p))
        active=np.array([0,0,1,0],bool)
        value=np.tile([0.,1.],(4,2,1))
        for m in ('standalone','direction','residual'):
            q=predictions(p,value,np.tile(active[:,None],(1,2)),m,1.)
            np.testing.assert_array_equal(q[:,~active,0],p[:,~active])
            a=apply(z,active,active,np.where(active,0,-1),q[:,:,0])
            np.testing.assert_array_equal(a['pred'][0],[0,0,1,0])
            changes=advantages(z,np.array([0,0,1,0]),q)
            np.testing.assert_array_equal(changes['fixed'],[1,1])
            np.testing.assert_array_equal(changes['hurt'],[0,0])
