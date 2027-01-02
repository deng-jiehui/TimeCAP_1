import unittest
from value_transferaudit import (np,homologous,decisions,AGREE,OTHER,LOCAL,POOL,REVERSE,PROTECT,
        mature,agreement,delta,MAXIMUM)


class TestTransfer(unittest.TestCase):
    def test_key(self):
        a=dict(category='C',metric='today')
        b=dict(category='C',metric='yesterday')
        c=dict(category='D',metric='today')
        self.assertEqual(homologous([a,b,c],[c,b]).tolist(),[-1,1,0])
        with self.assertRaises(AssertionError):homologous([a],[a,a])

    def test_short_prefix_skipped(self):
        from value_transferaudit import active_dates
        z=dict(phase=np.r_[0,0,0,np.ones(38,int)],times=np.arange(41),ids=np.arange(41))
        dates=np.concatenate(list(active_dates(z)))
        np.testing.assert_equal(dates,np.arange(3,41))

    def test_mature(self):
        z=dict(end=np.arange(6)+2,times=np.arange(6),start=np.arange(6)+np.arange(6)%2)
        self.assertEqual(mature(z,5).tolist(),[0,1,2])
        self.assertEqual(mature(z,5,0).tolist(),[0,2])

    def test_support(self):
        a=np.tile([1.,-1.,0.],(4,1))
        b=np.array([[2.,-2.,0.],[-1.,1.,0.],[0.,0.,0.],[1.,1.,-2.]])
        h=decisions(a,b,np.array([2,1,0,1]))
        self.assertFalse(h[AGREE][1:].any())
        self.assertFalse(h[PROTECT][1].any())
        np.testing.assert_array_equal(h[REVERSE]+h[PROTECT],a)
        np.testing.assert_array_equal(h[POOL][2],a[2])
        self.assertFalse(h[OTHER][2].any())
        self.assertTrue(np.allclose(h[LOCAL].sum(1),0.))

    def test_sign(self):
        x=np.array([np.nan,2.,-1.,0.])
        y=np.array([1.,1.,1.,0.])
        z=agreement(x,y)
        self.assertEqual([z[k] for k in ('observed','pos','neg','ties')],[3,1,1,1])

    def test_cap(self):
        x=np.array([[0.,12.],[.2,-1.]],float)
        y=delta(x,np.array([[.25,-.25],[.5,-.5]]))
        self.assertFalse(y[0,0].any())
        self.assertAlmostEqual(np.max(np.abs(y)),MAXIMUM)
        np.testing.assert_allclose(y.sum(2),0.)


if __name__=='__main__':unittest.main()
