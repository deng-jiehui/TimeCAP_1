import unittest
from value_matchingclock import np,sample,tilt,panel


class MatchedRetrieval(unittest.TestCase):
    def setUp(self):
        self.at=np.arange(13)*5
        self.y=np.array([0,0,-1,1,0,0,-1,0,0,1,0,1,0])
        self.i=np.array([9,6,4])
        self.r=(2,10)

    def test_nearest_and_boundary(self):
        exact=sample(self.at,self.y,self.r,self.i,False,None,1)
        np.testing.assert_array_equal(exact,[[8,7,5]])

    def test_known_flag_not_sign(self):
        idx=sample(self.at,self.y,self.r,self.i,True,None,1)
        np.testing.assert_array_equal(idx,[[3,2,5]])
        alt=sample(self.at,-self.y,self.r,self.i,True,None,1)
        np.testing.assert_array_equal(idx,alt)
        self.assertIsNone(sample(self.at,self.y,(4,10),self.i,True,None,1))

    def test_many_samples(self):
        def batch(y):
            return sample(self.at,y,self.r,self.i,False,np.random.default_rng(38),180)
        self.assertTrue((batch(self.y)==batch(np.zeros_like(self.y))).all())
        raw=batch(self.y)
        self.assertFalse(np.isin(raw,self.i).any())
        self.assertGreater(np.unique(raw,axis=0).shape[0],10)
        self.assertTrue(np.all(np.diff(np.sort(raw,1))>0))

    def test_preserve_readout(self):
        expected=panel(self.at[self.i],self.y[self.i],80)[2]
        self.assertAlmostEqual(expected,tilt(self.y[self.i]))
        self.assertEqual(0.,tilt(np.zeros(3,int)))


if __name__=='__main__':unittest.main()
