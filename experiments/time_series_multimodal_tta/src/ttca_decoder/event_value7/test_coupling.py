"""No leakage through the query, no update without a receipt, no free prior drift."""
import unittest
import numpy as np
import value_odds as v
from value_antecedent import parse,match
from value_lexicon import STATION,VIEW,ARTICLE,constraints


class Coupling(unittest.TestCase):
    def test_martingale(self):
        p=np.array([0.,1.e-16,.20,.50,.83,1.-1.e-16,1.])[:,None,None]
        mu=np.array([.01,.05,.42,.95,.99])[None,:,None]
        theta=np.array([0.,.01,1.,2.])[None,None,:]
        a,b=v.coupling(p,mu,theta)
        yes=v.increment(p,a);no=v.increment(p,b)
        np.testing.assert_allclose(mu*yes+(1.-mu)*no,np.broadcast_to(p,a.shape),atol=1.e-12)
        np.testing.assert_allclose(a-b,np.broadcast_to(theta,a.shape),atol=1.e-12)
        self.assertTrue(np.all(yes>=p-1.e-12)and np.all(no<=p+1.e-12))
        self.assertAlmostEqual(float(a[3,1,2]),float(-b[3,-2,2]))

    def test_every_class(self):
        rng=np.random.RandomState(2026)
        p=rng.dirichlet([.11,.2,.5],(3,20))
        c=np.arange(20)%3
        x=np.take_along_axis(p,np.broadcast_to(c[None,:,None],(3,20,1)),axis=-1)[...,0]
        mu=rng.uniform(.01,.99,20)
        a,b=v.coupling(x,mu,np.full(20,2.))
        mixture=v.posterior_(p,c,a)*mu[:,None]+v.posterior_(p,c,b)*(1.-mu[:,None])
        np.testing.assert_allclose(mixture,p,atol=1.e-12)
        np.testing.assert_array_equal(v.posterior_(p,c,a*0.),p)

    def test_negative_requires_coverage(self):
        a=np.array([[0.,0.],[1.,np.nan],[0.,np.nan],[np.nan,np.nan]])
        np.testing.assert_equal(v.evidence(a,[0,1]),[0.,1.,np.nan,np.nan])
        self.assertTrue(np.isnan(v.evidence(a,[])).all())

    def test_polarity(self):
        self.assertEqual(parse('-RA, TSRA, -RA'),('query',('-ra','tsra')))
        self.assertFalse(match('light rain (-RA)','ra',STATION))
        self.assertTrue(match('light rain (-RA)','-ra',STATION))
        self.assertFalse(match('high return','low return',VIEW))
        self.assertTrue(match('announced','rates announced',ARTICLE))
        self.assertEqual(parse('STOP.'),('stop',()))

    def test_temporal_coverage(self):
        a=dict(groups=[dict(kind='initial',a=0,b=12,body='3SM RA'),
                       dict(kind='from',a=12,b=24,body='SKC')])
        self.assertIsNone(constraints(a,24,25,'normal'))
        self.assertEqual(constraints(a,12,20,'normal'),{})
        self.assertEqual(constraints(a,0,12,'excerpt'),None)
        self.assertEqual(constraints(a,0,24,'length'),{'rain (RA)':.5})

    def test_conditioned(self):
        # Forecast score and report always agree. An event with no variation adds no useful contrast.
        m=120
        h=dict(y=np.arange(m)%2,p=np.full((m,2),.5),context=np.ones((m,1)))
        x=np.column_stack([h['y'],1.-h['y'],np.zeros(m),np.full(m,np.nan)])
        mu,r=v.estimation(h,x,np.ones((1,1)),np.ones(4,int))
        np.testing.assert_allclose(mu[0],[.5,.5,.01,.01])
        self.assertTrue(np.array_equal(r[3],[2.,0.,0.,0.]))


if __name__=='__main__':unittest.main()
