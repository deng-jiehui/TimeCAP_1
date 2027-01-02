"""Each declared quantity is timed and cannot depend on another security or future value."""
import unittest
from unittest.mock import patch
import numpy as np
import value_replybank as b
import value_replyloss as q


class Package(unittest.TestCase):
    def test_read_one_window(self):
        def pack(t):return [1.,1.,1.,1.,t,t,t,t,t,t,t]
        keys=(np.arange(30)*b.H).tolist();rows={k:pack(k)for k in keys}
        cuts=np.array([24*b.H,25*b.H,26*b.H])
        with patch.object(b,'station',return_value=(keys,rows,'url')):
            r,at,idx=b.weather_record('A',cuts,0)
            self.assertTrue(np.all(at<cuts))
            self.assertEqual(r[:,0].tolist(),[24.,24.,24.])
            self.assertEqual(r[0,-2],23*b.H)
            rows[25*b.H][2]=11.
            later,_,_=b.weather_record('A',cuts,0)
            np.testing.assert_array_equal(r[:2],later[:2])
            self.assertEqual(later[2,0],34.)
        del keys[7]
        with patch.object(b,'station',return_value=(keys,rows,'url')):
            d,at,idx=b.weather_record('A',cuts,0)
            self.assertTrue(np.isnan(d).all()and (idx==-1).all())

    def test_volume(self):
        v=np.ones((2,60,5))
        v[:,30:,4]=4.
        ok=np.ones((2,60),bool);ok[1,-1]=False
        x=b.session_stats(v,ok)
        self.assertEqual(x[0,0],0.)
        self.assertTrue(np.isnan(x[0,4]))
        self.assertAlmostEqual(x[0,5],np.log(121/31))
        self.assertTrue(np.isnan(x[1]).all())

    def test_score(self):
        x=np.arange(100.)[:,None]-49.5
        p=np.tile([[.5,.5]],(100,1))
        y=(x[:,0]>0).astype(int)
        ask=np.array([[-500.],[0.],[500.]])
        d=q.response(p,x,ask,y)
        self.assertAlmostEqual(d[1,0],0.)
        self.assertLessEqual(np.max(abs(d)),q.MAXIMUM)
        self.assertGreater(d[2,1],0.)
        np.testing.assert_allclose(d.sum(-1),0.,atol=1.e-9)

    def test_ghost(self):
        x=np.arange(100.)[:,None]-49.5
        p=np.tile([[.5,.5]],(100,1))
        y=(x[:,0]>0).astype(int)
        ask=np.array([[-500.],[np.nan],[500.]])
        d,h=q.apply(p,y,x,p[:3],ask,np.array([0,1]))
        self.assertEqual(h[:,0].tolist(),[True,False,True])
        self.assertTrue((d[1]==0.).all())

    def test_maturity(self):
        z=dict(times=np.arange(300),phase=np.arange(300)//150,end=np.arange(300)+1,ids=np.arange(300))
        z['times'][59:66]=59
        for before,after in q.batches(z):
            self.assertLess(z['end'][before].max(),z['times'][after].min())
            self.assertFalse(set(z['times'][before])&set(z['times'][after]))
            self.assertEqual(len(np.unique(z['phase'][after])),1)


if __name__=='__main__':unittest.main()
