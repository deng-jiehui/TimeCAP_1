"""Clock, word controls and forecast residuals must not alter unavailable days."""
import unittest
import numpy as np
from value_evidencepower import transfer,batches,MAXIMUM,EPSILON
from value_titleclock import divide,WORDS,WHEN
from value_timeeffect import by_source


class TestPower(unittest.TestCase):
    def test_clock_is_independent(self):
        s='Available by Mon 2010-01-01. Released by PUBLIC. Title: Rain rating drops'
        a=divide(s);b=divide(s.replace('2010','2013'));c=divide(s.replace('Rain','External'))
        self.assertEqual(a[WORDS],b[WORDS])
        self.assertNotEqual(a[WHEN],b[WHEN])
        self.assertNotEqual(a[WORDS],c[WORDS])
        self.assertEqual(a[WHEN],c[WHEN])
        with self.assertRaises(AssertionError):divide('bad')

    def test_bags(self):
        a=by_source(['x','scheduled','x','a'],np.array([0,3,3,4]),[0,1,2])
        self.assertEqual(a[0]['x'].tolist(),[0,2])
        self.assertNotIn('scheduled',a[0])
        self.assertFalse(a[1])
        self.assertEqual(a[2]['a'].tolist(),[3])

    def test_chronology(self):
        pre=np.arange(40);late=np.arange(28)
        z=dict(times=np.arange(40,68)*5)
        ends=np.arange(68)*5+6
        seq=list(batches(z,pre,late,ends))
        np.testing.assert_array_equal(np.concatenate([i for h,i in seq]),40+late)
        for h,i in seq:self.assertLess(np.max(ends[h]),min(i)*5)

    def test_counterfactual(self):
        rng=np.random.default_rng(91);x=rng.normal(size=(100,120))
        x[-1]=np.nan;x[:40,:12]=np.nan
        p=np.tile([.4,.6],(100,1));y=(x[:,35]>0.).astype(int)
        earlier=np.arange(80);late=np.arange(80,100)
        for scale in [True,False]:
            change=transfer(p,y,x,earlier,late,scale)
            self.assertFalse(change[-1].any())
            self.assertTrue((np.abs(change)<=MAXIMUM+EPSILON).all())
            y2=y.copy();y2[late]=1-y[late]
            np.testing.assert_array_equal(change,transfer(p,y2,x,earlier,late,scale))
            redacted=x.copy();redacted[late]=np.nan
            self.assertFalse(transfer(p,y,redacted,earlier,late,scale).any())


if __name__=='__main__':unittest.main()
