import unittest
import numpy as np
import value_clockfacts as c
import value_periodfacts as w
import value_halfperiods as h


class Economic(unittest.TestCase):
    @staticmethod
    def bars():
        a=np.ones([21,60,5])
        a[:,:,:4]*=10
        a[:,-1,[1,3]]=15
        a[-1,:,4]=3
        return a

    def test_units(self):
        a=self.bars()
        for future in (True,False):
            z,n=c.extract(a,future)
            m=5 if future else 100*np.log(1.5)
            np.testing.assert_allclose(z[:,:2],m)
            self.assertTrue(np.isnan(z[:20,-1]).all())
            self.assertAlmostEqual(z[-1,-1],np.log(181)-np.log(61))

    def test_windows(self):
        a=self.bars()
        a[0,:5]=np.nan
        a[1,-5:]=np.nan
        a[2,:,:]=np.nan
        a[3,1:32]=np.nan
        a[4,1:31]=np.nan
        z,n=c.extract(a,True)
        self.assertTrue(np.isnan(z[:4]).all())
        self.assertTrue(np.isfinite(z[4,0]))
        np.testing.assert_equal(n[:5],[55,55,0,29,30])

    def test_disagreement(self):
        a=np.zeros((3,len(c.NAMES)))
        a[1,0]=2.
        a[1,1]=-2.
        a[2,0]=np.nan
        s=c.compare(a,np.zeros(3))
        self.assertEqual(s['momentum'][0],s['momentum'][1])
        self.assertEqual(s['spread'][1],4)
        self.assertEqual(s['width'][0],0.)
        self.assertAlmostEqual(s['breadth'][1],1./len(c.NAMES))
        self.assertTrue(all(np.isnan(v[2])for v in s.values()))

    def test_prior(self):
        a=self.bars()
        x,_=c.extract(a,False)
        a[-1,:,4]*=100
        y,_=c.extract(a,False)
        np.testing.assert_equal(x[:-1],y[:-1])


class Forecast(unittest.TestCase):
    def test_interval_placement(self):
        u,v=w.SCALE[:2]
        k=w.DURATION
        p=[(k,2*k,{u:'80',v:'.02-.04'}),(0,k,{u:'20',v:'0'})]
        a=h.halves(p,0,w.DAY)
        np.testing.assert_allclose(a,[[20,0,0,0],[80,.02,.04,.02]])
        self.assertTrue(np.isnan(h.halves(p,1,w.DAY+1)).all())
        self.assertTrue(np.isnan(h.halves(p+p[:1],0,w.DAY)[1]).all())

    def test_incomplete(self):
        u,v=w.SCALE[:2]
        p=[(0,w.DURATION,{u:'0',v:'0'})]
        a=h.halves(p,0,w.DAY)
        self.assertTrue(np.isnan(a[1]).all()and (a[0]==0).all())

    def test_missing_is_not_dry(self):
        a=dict(ticks=[i*w.HOUR*3 for i in range(7)],interval=[(0,w.DURATION,w.DURATION)],
            groups=([[10,1,2,1]],np.arange(42).reshape(7,6)))
        x,t,n=w.exact(a,0,w.DAY)
        self.assertEqual(n,[4,3])
        self.assertTrue(np.isfinite(x[:16]).all())
        self.assertTrue(np.isnan(x[16:]).all())
        self.assertEqual(x[4+2],11.)

    def test_duplicate_period(self):
        a=dict(ticks=[i*w.HOUR*3 for i in range(8)],interval=[(0,w.DURATION,w.DURATION),
              (w.DURATION,w.DAY,w.DURATION)],groups=([[10,1,2,1],[20,1,2,1]],np.arange(48).reshape(8,6)))
        x,t,n=w.exact(a,0,w.DAY)
        self.assertEqual(t,-1)
        self.assertTrue(np.isnan(x[:4]).all())
        self.assertEqual(n,[4,4])


if __name__=='__main__':unittest.main()
