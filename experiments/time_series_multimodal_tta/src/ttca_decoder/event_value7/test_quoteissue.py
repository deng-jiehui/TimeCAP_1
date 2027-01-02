"""Artificial pre-cutoff grids, plus conservative archive fallback."""
import numpy as np
from unittest import TestCase
import value_quoteissue as q
import value_pagehistory as hist


class Reaction(TestCase):
    def setUp(self):
        t=np.arange(q.DAY,2*q.DAY+1,60)
        x=np.linspace(500.,550.,len(t))
        self.t=t
        self.bar=dict(end=t,last=x,bid=x-.1,ask=x+.1,last_ms=t*1000-1,high=x+.1,low=x-.1,count=t*0+2)

    def test_strict(self):
        when=2*q.DAY
        m=q.visible(when,self.bar,q.NORMAL)
        lag=q.visible(when,self.bar,q.OLDER)
        self.assertEqual(self.t[m],when-360)
        self.assertEqual(self.t[lag],when-3960)
        self.assertIsNone(q.visible(when,self.bar,q.OLD))

    def test_no_future(self):
        when=2*q.DAY
        x,v,h=q.sample(self.bar,when,q.NORMAL)
        self.assertTrue(np.all(v>0))
        self.assertTrue(np.isfinite(x).all())
        self.assertAlmostEqual(x[0,-1],2.)
        self.assertTrue(h<(when-300)*1000)
        for name in ('bid','last','ask','low','high'):
            self.bar[name][self.t>=when-300]=1e5
        y,w,a=q.sample(self.bar,when,q.NORMAL)
        np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(v,w)
        self.assertEqual(h,a)

    def test_sparse(self):
        data={k:v[-1:]for k,v in self.bar.items()}
        out,c,stamp=q.sample(data,2*q.DAY+360,q.NORMAL)
        self.assertTrue(np.isnan(out).all())
        self.assertTrue(np.all(c==0))
        self.assertEqual(stamp,0)

    def test_cases(self):
        self.assertIn('unverified',hist.CASES)
        self.assertIn('mixed',hist.CASES)


if __name__=='__main__':
    import unittest
    unittest.main()
