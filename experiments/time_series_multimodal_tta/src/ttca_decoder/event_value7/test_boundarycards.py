import unittest
from datetime import datetime
import numpy as np
import value_verticals as s
import value_pointshelf as p
import value_boundarycards as c


def raw():
    return dict(stamp=np.array([600]*4),expiry=np.array([1]*4),volume=np.ones(4),
      call=np.array([False,False,True,True]),strike=np.array([98.7,99.3,100.7,101.3]),
      price=np.array([.6,.9,.6,.45]))


def measure(g):
    return s.verticals(g,np.array([100.]),np.array([600]),np.array([True]),1860,.01)


class Verticals(unittest.TestCase):
    def test_order_and_sign(self):
        d,n=measure(raw());s.audit(d,1860)
        np.testing.assert_allclose(d['slope'],[.5,.25])
        self.assertEqual(n,0)
        reverse={k:v[::-1]for k,v in raw().items()}
        r,_=measure(reverse)
        for k in d:np.testing.assert_array_equal(r[k],d[k])

    def test_expiry_and_crossing_required(self):
        g=raw();g['expiry'][0]+=1;g['strike'][2]=101.1
        d,_=measure(g)
        self.assertEqual(len(d['slope']),0)

    def test_time_or_asset_gap_is_a_miss(self):
        g=raw()
        d,_=s.verticals(g,np.array([np.nan]),np.array([600]),np.array([True]),1860,.01)
        self.assertEqual(len(d['slope']),0)
        with self.assertRaises(AssertionError):
            s.verticals(g,np.array([100.]),np.array([600]),np.array([True]),1800,.01)

    def test_impossible_or_zero_volume(self):
        g=raw();g['price'][0]=3.;g['volume'][2]=0
        d,n=measure(g)
        self.assertEqual(n,1)
        self.assertEqual(len(d['slope']),0)

    def test_both_sides_must_be_contemporaneous(self):
        d,_=measure(raw())
        self.assertEqual(list(c.paired(d,.01,1860,0)),[])
        q={k:np.tile(v,2)for k,v in d.items()};q['stamp'][2:]+=60
        q['issue'][2:]+=60
        paired=list(c.paired(q,.01,1920,0))
        self.assertEqual(len(paired),1)
        np.testing.assert_allclose(paired[0]['x'][0][:2],[.5,.25])
        q['expiry'][3]+=1
        self.assertEqual(list(c.paired(q,.01,1920,0)),[])


class Reports(unittest.TestCase):
    def test_range_or_explicit_zero_only(self):
        self.assertEqual(p.amount('.01-.10'),(.01,.1))
        self.assertEqual(p.amount('0'),(0.,0.))
        for token in ('','MM','T','0.50-.10','-1','4.2+','0-'):
            self.assertIsNone(p.amount(token))
        with self.assertRaises(ValueError):p.intervals({'QPF 12HR':' 01 '[:-1]+'x'},[0])

    def test_issue_after_clock_or_tied(self):
        q=lambda a,h:dict(available=a,station='station',hash=h)
        b=c.latest([q(0,'a'),q(5,'b'),q(5,'b'),q(5,'d'),q(10,'y')],np.array([10]),(0,5))
        self.assertEqual(set(b[0,10,'station']),{'b','d'})
        self.assertEqual(set(b[5,10,'station']),{'a'})

    def test_station_periods_and_snapshot_alignment(self):
        h=c.HOUR
        d=dict(periods=[(-12*h,0,{'QPF 12HR':'1','POP 12HR':'100'}),
              (0,12*h,{'QPF 12HR':'.01-.2','POP 12HR':'80'})],
               points=[(j*h,dict(TEMP='38',RH='68',RAIN='L')if j else dict(TEMP='37',RH='30'))
                       for j in range(0,24,3)])
        a=c.covered(d,0,6*h)
        self.assertEqual(a['ticks'],[0,3*h])
        self.assertEqual(a['interval'],[[0,12*h,6*h]])
        self.assertIsNone(c.covered(d,12*h,24*h))
        np.testing.assert_allclose(c.summary(a)[0][:4],[80,.01,.2,.19])
        self.assertEqual(c.summary(a)[0][6],1.5)
        self.assertIsNone(c.snapshots(dict(TEMP='20',RH='80',RAIN='unknown')))

    def test_reconcile_publication_time(self):
        clock=datetime(2014,5,19,2,55)
        correctly_stamped=['FOUS51 KOKX 190251','1051 PM EDT SUN MAY 18 2014']
        self.assertEqual(max(p.timing(clock,correctly_stamped)),clock)
        with self.assertRaises(ValueError):p.timing(clock,correctly_stamped+correctly_stamped)


if __name__=='__main__':unittest.main()
