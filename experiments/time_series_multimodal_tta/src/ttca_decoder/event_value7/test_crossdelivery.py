import unittest
from types import SimpleNamespace
from datetime import timezone,datetime
import numpy as np
import value_crossoptions as o
import value_crossevaluate as v
import value_crossbind as r
import value_crossdecode as c
import value_crossfactor as g
import value_crossmerge as m
from value_family import pairs
import value_minutespages as z
from value_minutesfile import entry,BASE


class Delivery(unittest.TestCase):
    def test_copies(self):
        keys=['XYZ','XYZ0']
        lines=['XYZ | data | x y | 7 | +1','XYZ0 | data | z | 9 | +3']
        pick=lambda s:c.recover(s,keys,[0,1],lines)
        self.assertEqual(pick('XYZ | data'),0)
        self.assertEqual(pick('XYZ | data | x y | 7 | +1'),0)
        self.assertEqual(pick('XYZ | data | x y | 8 | +1'),-1)
        self.assertEqual(pick('NONE XYZ | data'),-1)
        self.assertEqual(pick('XYZ | dat'),-1)
        self.assertEqual(pick('XYZ0 | data'),1)

    def test_named(self):
        check=lambda x:r.parse(x,['XYZ','ABC'],[0])
        self.assertEqual(check('xyz.'),('ok',0))
        self.assertEqual(check('NONE'),('stop',-1))
        self.assertEqual(check('ABC'),('off_menu',-1))
        self.assertEqual(check('XYZ ABC'),('invalid',-1))

    def test_same_budget(self):
        actions=np.array([[0,1,0],[1,1,0],[2,2,0],[0,1,1]])
        kind=np.array(['live','now','now','live'])
        fee=np.array([[1,1,0,1],[0,0,1,0],[1,1,1,1]])
        initial=np.array([0,0,-1])
        sc=np.array([[1.,4.,8.,3.],[0.,0.,0.,0.],[1.,0.,.1,.5]])
        a=lambda k:o.matched(actions,initial,sc,np.full_like(sc,-np.inf),fee,kind,k)
        np.testing.assert_equal(a(o.BUDGET),[1,0,-1])
        np.testing.assert_equal(a(o.SOURCE),[3,0,-1])
        np.testing.assert_equal(a(o.CLASS),[3,0,-1])
        np.testing.assert_equal(a(o.EVENT),[1,0,-1])

    def test_mechanism(self):
        self.assertGreater(len(pairs(o.primary())),0)
        self.assertGreater(len(pairs(o.further())),0)
        self.assertGreater(len(pairs(m.primary())),0)
        for name in o.ARMS:self.assertIn(v.policy(name)[0],o.BUY)
        for a in g.GROUPS.values():
            self.assertTrue(set(a)<=set(o.ARMS))
            self.assertEqual(a[-1],o.BOTH)
        self.assertEqual(v.policy(o.ACTED),(o.DO,o.BRIDGE,o.ALWAYS))
        self.assertEqual(v.policy(o.DIRECT_READ),(o.BOTH,o.DIRECT,o.BOTH))


class Minutes(unittest.TestCase):
    def test_target(self):
        self.assertTrue(z.title_matches(z.RELEASE+' April 30–May 1, 2019 A joint meeting', '20190501'))
        self.assertFalse(z.title_matches(z.RELEASE+' April 30–May 19, 2019 A joint meeting', '20190501'))

    def test_age(self):
        a=dict(available=100,published=50);b=dict(available=99,published=80)
        self.assertIsNone(z.latest([a],100))
        self.assertIs(z.latest([b,a],101),b)
        self.assertIsNone(z.latest([a,b],101,3))
        self.assertIsNone(z.latest([a,b],101,span=20))

    def test_edition(self):
        p=dict(published=1000000000);d=dict(modified='Wed, 14 Nov 2001 09:00:00 GMT')
        dt=datetime(2002,1,1,tzinfo=timezone.utc)
        a=SimpleNamespace(creation_date=dt,modification_date=dt)
        q=z.timing(p,d,a)
        self.assertEqual(q['available'],int(dt.timestamp())+z.LAG)
        self.assertEqual(q['later'],q['available']+z.ALT)

    def test_exact_host(self):
        x='<div id="article">April 08, 2020 '+z.RELEASE+' For release at 2:00 p.m. EDT '
        body='<a href="/monetarypolicy/files/fomcminutes20200315.pdf">PDF</a></div>'
        meta=dict(url=z.AGENCY+'/',sha256='doc')
        when=datetime(2020,4,8,14,tzinfo=BASE)
        self.assertEqual(entry(x+body,meta,when)['meeting'],'20200315')
        with self.assertRaises(AssertionError):
            entry(x+body.replace('href="/','href="https://else.invalid/'),meta,when)


if __name__=='__main__':unittest.main()
