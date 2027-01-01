"""Observation identity, conflict handling, time replacement and expected posterior."""
import unittest
import numpy as np
import value_facets as facets
import value_sense as sense
import value_qualifier as qual
import value_subtype as sub
import value_counsel as counsel


class TestSubtype(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(2026)

    def test_snowfall(self):
        for q in ('0','00-00','0-0','M','NONE'):self.assertFalse(facets.snowfall(q))
        self.assertEqual(facets.snowfall('T'),facets.TRACE)
        for q in ('3','2-5','00-01'):self.assertEqual(facets.snowfall(q),facets.EXTRA)

    def test_periods(self):
        from unittest.mock import patch
        start=2*facets.SPAN
        spans=[dict(field='TEMP',end=start+3*3600*i,token='32')for i in range(8)]
        spans+=[dict(field=name,end=start+hour*3600,token=token)for name,hour,token in (
             ('RAIN',24,'D'),('SNOW',0,'L'),('QPF 12HR',6,'1.0'),('POP 12HR',24,'80'),
             ('QPF 12HR',24,'0.2'),('QPF 12HR',12,'0.2'))]
        with patch.object(facets,'additions',return_value=[]):
            d=facets.point(dict(spans=spans),start)
            self.assertEqual(d['peak'],{'snow':.75})
            self.assertEqual(d['gain'],.8);self.assertEqual(d['value'],.4)

    def test_bound_words(self):
        vocab=['light rain (-RA)','rain (RA)','grosser']
        self.assertEqual(sense.parse('-RA;RA;rain (RA);rainfall',vocab),
                      ('matched',vocab[:2],['rainfall']))
        self.assertEqual(sense.parse('STOP.',vocab)[0],'stop')
        for q in ('a;b;c;d;e;f;g;h;i','x\ny'):self.assertEqual(sense.parse(q,vocab)[0],'invalid')
        self.assertEqual(sense.parse('RAZ',vocab)[0],'unresolved')

    def test_missing(self):
        x=np.asarray([[1.,np.nan],[0.,np.nan],[0.,0.],[np.nan,np.nan]])
        np.testing.assert_equal(qual.peak(x,(0,1)),[1.,np.nan,0.,np.nan])
        np.testing.assert_equal(qual.peak(x,()),[0.,0.,0.,np.nan])

    def test_disjoint(self):
        a=np.array([0.,.25,1.,0.,0.,.8,np.nan])
        b=np.array([0.,0.,0.,.5,1.,.6,1.])
        np.testing.assert_equal(qual.response(a,b),[0,1,2,3,4,5,-1])
        np.testing.assert_equal(qual.response(a,b,'trigger'),[0,1,1,3,3,5,-1])
        np.testing.assert_equal(qual.response(a,b,'combined'),[0,1,2,1,2,2,-1])

    def test_identity(self):
        p=np.array([[[0.,.00001,.1,.5,.8,.99,1.]]])
        for _ in range(30):
            mu=self.rng.dirichlet(np.full(6,.1),size=(1,7))
            m=self.rng.normal(0.,8.,(7,6))
            t=sub.allowed(m,'calibrated')
            delta=sub.couple(p,mu,t)
            ratio=np.exp(delta)
            q=p[...,None]*ratio/(1.+p[...,None]*(ratio-1.))
            np.testing.assert_allclose((mu*q).sum(-1),p,atol=1.e-8)
            self.assertLessEqual(abs(delta).max(),sub.BOUND+1.e-8)
            np.testing.assert_equal(sub.extract(np.full((1,7),-1,dtype=int),delta),0.)

    def test_deterministic(self):
        p=self.rng.random((3,5,7))
        mu=np.eye(6)[np.zeros((5,7),int)]
        theta=self.rng.uniform(-.5,.5,(7,6))
        d=sub.couple(p,mu,theta)
        np.testing.assert_equal(sub.extract(np.zeros((5,7),int),d),0.)
        with self.assertRaises(KeyError):sub.allowed(theta,'hidden')

    def test_no_historical_skill(self):
        z=np.array([1.,-1.,0.,.2])
        h=dict(g=z,previous=np.array([0.,-2.,0.,.4]),ahead=z,f=z,disp=z**2)
        np.testing.assert_allclose(counsel.fee(h,'replicated'),[.5,0.,0.,0.])
