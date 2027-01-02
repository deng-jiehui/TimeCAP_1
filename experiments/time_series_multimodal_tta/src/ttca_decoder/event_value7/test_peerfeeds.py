import unittest
from value_peerfeeds import (np,aligned,synchronized,weekly,DAY,WINDOW,HALF,METRICS)


class TestSameIssue(unittest.TestCase):
    def test_clock(self):
        t=np.array([4,4,7])
        self.assertEqual(aligned(t,np.arange(2,9)).tolist(),[2,2,5])
        with self.assertRaises(AssertionError):aligned(t,np.array([4,5,8]))

    def test_sales(self):
        x=np.ones((2,3,WINDOW,5))
        x[0,0,16]=np.nan
        x[0,2,16,3]=250.
        x[1,0,HALF:]=np.nan
        r,k,shared=synchronized(x)
        self.assertFalse(shared[0,16])
        self.assertTrue(np.array_equal(k[0,0],k[0,2]))
        self.assertAlmostEqual(r[0,2,0],0.)
        self.assertTrue(np.isnan(r[1,:,2*len(METRICS)]).all())
        self.assertEqual(k[0,0,0],(1<<WINDOW)-1-(1<<16))

    def test_lags(self):
        book=[(i*DAY,i/2.,'item'+str(i))for i in range(1,7)]
        x,items=weekly(book,5*DAY,DAY)
        self.assertEqual(items[-1][0],3*DAY)
        self.assertEqual(x[:4],[1.5,1.,.5,0.])
        self.assertIsNone(weekly(book,4*DAY,DAY))
        self.assertIsNone(weekly(book,30*DAY,0))


if __name__=='__main__':unittest.main()
