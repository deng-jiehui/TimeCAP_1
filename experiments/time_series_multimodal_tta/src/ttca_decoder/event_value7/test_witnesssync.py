import unittest
import numpy as np
import value_witnesssync as v


class Synchronization(unittest.TestCase):
    def test_order(self):
        self.assertEqual(v.ordering([4,1,2],[1,3,2]),[1,4,2])
        self.assertEqual(v.ordering([6,5,4],[1,3,2]),[6,5,4])

    def test_overlap(self):
        have=np.ones((3,5,100),bool);cap=np.ones((3,5),bool)
        have[0,0,42]=False;have[1,0,44]=False
        cap[1,1]=False
        have[1,2,:5]=False;have[0,3,-5:]=False
        have[2,4,5:56]=False
        ok=v.sync(have,np.ones_like(have[0]),cap)
        self.assertEqual(ok.sum(),98)
        self.assertTrue(np.all(~ok[1:]))
        self.assertFalse(ok[0,42]or ok[0,44])
        np.testing.assert_equal(ok,v.sync(have[::-1],np.ones_like(have[0]),cap[::-1]))

    def test_padded_session(self):
        h=np.ones((2,3,70),bool);ok=np.ones((3,70),bool)
        ok[:,:20]=False
        h[:,:,:20]=False;h[0,1,20:24]=False
        v1=v.sync(h,ok,np.ones((2,3),bool))
        np.testing.assert_equal(v1.sum(1),[50,46,50])
        h[1,1,10]=h[0,1,10]=True
        with self.assertRaises(AssertionError):v.sync(h,ok,np.ones((2,3),bool))


if __name__=='__main__':unittest.main()
