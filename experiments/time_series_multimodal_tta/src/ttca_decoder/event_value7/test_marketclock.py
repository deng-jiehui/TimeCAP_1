"""No instrument can stand in for an untraded side, missing minute or unavailable vintage."""
import unittest
import numpy as np
import value_crossmarket as src
import value_marketclock as q
import value_dailychain as c
import value_fundindex as f
import value_pairprints as p


class MarketClock(unittest.TestCase):
    def test_names(self):
        self.assertEqual(src.name('VXX'),'data/stocks/1m/V/VXX.parquet')
        self.assertEqual(src.name('SPY2019'),'data/options/1m/SPY/2019.parquet')
        with self.assertRaises(AssertionError):src.name('VIX')

    def test_wrong_lag(self):
        rows=[dict(dst=m,symbol=q.PRIMARY,lag=k,rho=1./(1.+abs(k)))
              for m in (False,True)for k in q.OFFSETS]
        self.assertTrue(q.aligned(rows))
        rows[0]['rho']=2.
        self.assertFalse(q.aligned(rows))

    def test_half_session_and_release(self):
        start=q.us_open(18000)
        clock=np.array([start+210*60])
        stamps,ok=f.axis(clock)
        self.assertEqual(ok.sum(),210-c.HORIZON)
        self.assertTrue((stamps[:,ok[0]]>=start).all())
        self.assertLess(stamps.max()+q.LAG,clock[0])

    def test_no_synthetic_bars(self):
        x=np.array([[[10.,10.,10.,10.,1.],[np.nan]*5,[12.,12.,12.,12.,1.]]])
        select=np.ones((1,3),bool)
        a,n,*_=f.values(x,select,'return')
        self.assertAlmostEqual(a[0],100.*np.log(1.2))
        self.assertEqual(n[0],2)
        self.assertFalse(np.isfinite(f.values(x,select,'volatility')[0]).any())
        x[0,0]=np.nan
        self.assertFalse(np.isfinite(f.values(x,select,'return')[0]).any())

    def test_exclude_zero_and_wrong_expiry(self):
        stamp=np.array([99,100,100,100,101,102,200])
        expiry=np.array([2,0,1,2,8,9,1])
        admitted=c.near_date(stamp,expiry,np.array([100]),np.array([200]))
        np.testing.assert_array_equal(admitted,[False,False,True,True,True,False,False])

    def test_pair_labels_and_timing(self):
        c=np.array([False,True,False,True])
        bars=dict(stamp=np.array([60,60,120,120]),expiry=np.array([4,4,3,7]),
               call=c,strike=np.full(4,100.),price=np.array([1.,2.,3.,4.]),volume=np.ones(4))
        i=p.interactions(**bars)
        self.assertEqual(i.tolist(),[0])
        raw,seen,pairs=p.aligned(2000,np.full(2,100.),np.array([60,120]),bars,np.ones(2,bool))
        np.testing.assert_array_equal(seen,[2,2])
        np.testing.assert_array_equal(pairs,[1,0])
        self.assertAlmostEqual(raw[0,1],1.5)
        self.assertTrue(np.isnan(raw[1,1]))
        with self.assertRaises(AssertionError):
            p.aligned(120+q.LAG,np.full(2,100.),np.array([60,120]),bars,np.ones(2,bool))

    def test_no_lookahead_on_spot(self):
        bars=dict(stamp=np.array([60,60]),expiry=np.array([1,1]),call=np.array([False,True]),
                strike=np.full(2,100.),price=np.array([1.,2.]),volume=np.ones(2))
        raw,n,h=p.aligned(2000,np.array([np.nan,100.]),np.array([60,120]),bars,np.ones(2,bool))
        self.assertFalse(np.isfinite(raw).any())
        self.assertEqual(n.sum()+h.sum(),0)

    def test_discontinued_note(self):
        stamp=np.array([[f.NOTE_START-60,f.NOTE_START]])
        d=dict(start=stamp[0],price=np.ones((2,5)))
        x=f.fill(d,stamp,np.ones(stamp.shape,bool),'VXX')
        self.assertTrue(np.isnan(x[0,0]).all())
        self.assertTrue(np.isfinite(x[0,1]).all())


if __name__=='__main__':unittest.main()
