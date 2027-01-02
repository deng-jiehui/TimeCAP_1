import unittest
import numpy as np
import value_twincases as tc

class TwinTest(unittest.TestCase):
    def setUp(self):
        self.p=np.tile([.4,.6],(6,1))
        self.y=np.array([1,0,1,0,1,0])
        self.x=np.column_stack((self.y,np.ones(6),1.-self.y))
        self.lead=np.array([0,0,1,1,1,2])
        self.z=dict(start=self.lead+10,times=np.full(6,10),y=self.y,p=self.p[None])
        self.rules=dict(actions=tc.source.actions(3,2))
        self.n=np.ones_like(self.x,int)

    def test_pairs(self):
        i,j=tc.link(self.p,self.lead,self.y,0,1)
        self.assertEqual(len(i),2)
        self.assertEqual(len(set([*i,*j])),4)
        np.testing.assert_equal(self.lead[i],self.lead[j])
        self.assertTrue((self.y[i]>self.y[j]).all())

    def test_skips_forecasts_with_no_counterpart(self):
        i,j=tc.link(self.p,self.lead,np.ones(6),0,1)
        x=tc.difference(self.p,self.x,self.n>0,i,j,0,1)
        self.assertEqual(len(i),0)
        self.assertFalse(x['beta'].any())

    def test_opposite(self):
        m=tc.fit(self.z,self.x,self.n,self.rules)
        self.assertGreater(m['beta'][0],0)
        self.assertEqual(m['beta'][0],m['beta'][7])
        self.assertEqual(m['beta'][2],0)
        self.assertLess(m['beta'][4],0)
        self.assertEqual(m['win'][0],m['loss'][6])
        np.testing.assert_equal(m['beta'][::2],-m['beta'][1::2])

    def test_empty_side(self):
        self.n[self.y==0,0]=0
        m=tc.fit(self.z,self.x,self.n,self.rules)
        self.assertEqual(m['n'][0],0)
        self.assertEqual(m['beta'][0],0.)
        self.assertFalse(tc.change(self.z,self.x,self.n,self.rules,m)['shift'][:,0].any())

    def test_wrong_direction_and_missing(self):
        p=tc.fit(self.z,self.x,self.n,self.rules)
        self.n[0,0]=0
        h=tc.change(self.z,(self.x-.5)*16,self.n,self.rules,p)
        d=h['shift']
        self.assertFalse(d[0,0].any())
        self.assertFalse(d[:,1].any())
        self.assertFalse(d[1,0].any())
        self.assertGreater(d[2,0,1],0.)
        self.assertLessEqual(np.max(abs(d)),tc.MAXIMUM)
        self.assertLess(np.max(abs(d.sum(-1))),1.e-12)

    def test_misordered_stops(self):
        with self.assertRaises(AssertionError):
            tc.transition(self.z|dict(end=np.full(6,10)),self.z,self.x,self.x,self.rules)

if __name__=='__main__':
    unittest.main()
