"""Audit topic/schema binding and the separation of evidence from feedback."""
import unittest
from unittest.mock import patch
import numpy as np
import value_boundaryfeedback as f
import value_boundaryfields as field
import value_boundaryunits as unit


def entry(instrument,measure):
    return dict(region='',kind=f.POINTS,field=measure,instrument=instrument,
              topic=instrument+' peak '+measure)


class Match(unittest.TestCase):
    def test_location(self):
        rows=[entry('SAN JOSE AIRPORT','12h probability of precipitation'),
              entry('SAN FRANCISCO AIRPORT','12h probability of precipitation')]
        self.assertEqual(np.argmax(field.lexical(rows,'San Francisco airport 12 hour precipitation probability')),1)

    def test_name(self):
        row=entry('CENTRAL PARK','12h amount lower inches')
        row['region']='NWS/OKX'
        self.assertIn('york',field.alias('NYC temperature',row))
        self.assertEqual(field.conflict(field.alias('NYC precipitation probability 12 hour',row),row),'measure')

    def test_subtype(self):
        r=entry('CITY','Snow ice or freezing precipitation')
        self.assertFalse(unit.compatible('CITY precipitation forecast',r))
        self.assertTrue(unit.compatible('CITY snow forecast',r))
        self.assertTrue(unit.compatible('CITY precipitation forecast',entry('CITY','12h probability')))

    def test_frequency(self):
        row=entry('CITY','12h probability of measurable precipitation percent')
        self.assertEqual(field.conflict(field.alias('CITY hourly precipitation forecast',row),row),'resolution')

    def test_proxy(self):
        r=dict(kind=f.VERTICAL,topic='SPY ETF vertical spread at +/-2% last Upper call spread ratio',region='')
        self.assertTrue(field.conflict(field.alias('SPY intraday price action',r),r))
        self.assertTrue(field.conflict(field.alias('SPY intraday volume',r),r))
        self.assertFalse(field.conflict(field.alias('SPY last upper call spread ratio',r),r))

    def test_manifest(self):
        with patch.object(unit,'link') as cli,patch.object(unit,'spec',return_value={'base':'nominal'}):
            cli.side_effect=lambda *a: self.assertIn('binding',field.spec(None,None))
            unit.find(None,None,None,None,None,1)
        self.assertNotEqual(field.spec,unit.detail)


class Feedback(unittest.TestCase):
    def test_accounting(self):
        h={'paid':np.ones(4,bool)}
        rows=[dict(position=0,gain=.5,fixed=1.,found=True),dict(position=1,gain=0.,fixed=0.,found=False),
              dict(position=3,gain=-.25,fixed=-.5,found=True)]
        u=f.settle(h,np.ones((1,4)),rows)
        self.assertEqual((u['n'],u['seen']),(3,2))
        self.assertAlmostEqual(u['gain'][0],.25/3.)
        self.assertAlmostEqual(u['a'][0],.5)
        self.assertAlmostEqual(u['b'][0],-.25)
        self.assertAlmostEqual(u['net'][0],.5)
        self.assertAlmostEqual(u['fix'][0],1.)
        self.assertAlmostEqual(u['harm'][0],.5)

    def test_invalid_history(self):
        r=dict(position=0,gain=.5,fixed=1.,found=True)
        with self.assertRaises(AssertionError):f.settle({'paid':np.ones(2,bool)},np.ones((1,2)),[r,r])
        with self.assertRaises(AssertionError):f.settle({'paid':np.zeros(2,bool)},np.ones((1,2)),[r])

    def test_reversal(self):
        d=dict(arm=f.FIRST,query='old question',yes=False,reason='instrument')
        p=dict(n=34,seen=12,a=16.,b=-8.,fix=9.,harm=1.)
        for k in f.OUTCOMES:
            s=f.previous(d,p,k)
            self.assertIn('34 attempts, 12 matching',s)
            self.assertIn('old question',s)
            self.assertIn('instrument',s)
            if k==f.HIDDEN:self.assertNotIn('Gains',s)
            elif k==f.BACKWARD:self.assertIn('Gains -16.00 +8.00; corrected 1.0 and spoiled 9.0',s)
            else:self.assertIn('Gains +16.00 -8.00; corrected 9.0 and spoiled 1.0',s)

    def test_disjoint(self):
        cases={'a':{'0':{},'1':{}},'b':{'2':{}}}
        with patch.object(f,'learn',return_value=cases),patch.object(f,'encode',side_effect=lambda x,k:k):
            p,q=f.allocation('synthetic')
            self.assertFalse(set(f.request(p)[0])&set(f.request(q)[0]))
            self.assertEqual(len(f.request(p)[0])+len(f.request(q)[0]),3)
        f.allocation.cache_clear()


if __name__=='__main__':unittest.main()
