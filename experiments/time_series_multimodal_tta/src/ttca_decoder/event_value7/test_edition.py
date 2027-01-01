"""Timing, directional searches, prior preservation and mandatory counterfactuals."""
import unittest
import numpy as np
import value_tickets as v
from value_paid import fee,mixed,EPS
from value_odds import coupling


class TestEdition(unittest.TestCase):
    def test_identity(self):
        p=np.array([.01,.1,.5,.9,.99])
        for r in (.01,.5,.99):
            a,b=coupling(p,np.full_like(p,r),np.full_like(p,.63))
            np.testing.assert_allclose(mixed(p,a,b,r),0.,atol=EPS)
            np.testing.assert_allclose(mixed(p,a,b,0.),b,atol=EPS)
            np.testing.assert_allclose(mixed(p,a,b,1.),a,atol=EPS)

    def test_quote(self):
        self.assertEqual(v.spot('XAUUSD fall 240 minutes'),('XAUUSD',240,-1))
        for q in ('XAUUSD fall 234 minutes','XAUUSD 240 minutes','XAUUSD up and down 240',
                  'XAUUSD rise 240 or 30','XAUUSD or EURJPY fall 240'):
            self.assertIsNone(v.spot(q))
        a=np.arange(1,1+v.MIN,dtype=float)
        x=np.asarray([-v.MIN,0.,v.MIN,np.nan])
        np.testing.assert_allclose(v.point(x,-1,a),[1.-.5/v.MIN,0.,0.,np.nan])

    def test_announcement(self):
        r=dict(groups=[dict(kind='initial',a=1,b=5,body='-RA BKN025'),
                       dict(kind='from',a=5,b=7,body='TSRA')])
        self.assertEqual(v.release(r,3,7,'extent'),{'-RA':.5,'TSRA':.5})
        self.assertEqual(v.release(r,3,7,'excerpt'),{'TSRA':1.})
        self.assertEqual(v.release(r,5,7,'trigger'),{'TSRA':1.})
        self.assertIsNone(v.release(r,7,8,'trigger'))
        self.assertIsNone(v.release(None,0,7,'trigger'))

    def test_refuse(self):
        a=np.ones(5)
        d=dict(g=a.copy(),pair=a.copy(),v=a.copy(),f=a.copy(),old=np.zeros_like(a))
        d['g'][1]=0.;d['pair'][2]=0.;d['f'][3]=-1.;d['old'][4]=2.
        np.testing.assert_allclose(fee(d,'replicate'),[.5,0.,0.,0.,0.])
        np.testing.assert_allclose(fee(d,'utility'),a)
