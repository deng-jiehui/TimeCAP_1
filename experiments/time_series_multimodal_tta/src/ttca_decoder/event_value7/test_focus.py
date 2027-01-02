import unittest
import numpy as np
import value_refocus as t


class TestFocus(unittest.TestCase):
    def test_polarity_comes_from_history(self):
        a=np.array([.8,.5,.9])
        b=np.array([.7,.5,.8])
        h=np.array([[.25,0.,-.25],[.25,-.25,-.25]])
        ok=np.ones(3,bool)
        w=t.oriented(a,b,h,ok)
        self.assertTrue(w[0]>0 and w[1]==0. and w[2]<0)
        self.assertAlmostEqual(abs(w).sum(),1.)
        np.testing.assert_allclose(t.oriented(a,a,h,ok),w)
        np.testing.assert_allclose(t.oriented(b,a,-h,ok),-w)

    def test_degenerate_text_or_feedback_cannot_change_prediction(self):
        a=np.array([1.,2.,3.])
        h=np.ones((2,3))
        no=np.array([False,False,False])
        self.assertFalse(t.oriented(a,a,h,no).any())
        self.assertFalse(t.oriented(a,a,h*0.,~no).any())
        self.assertFalse(t.oriented(a*0.,a*0.,h,~no).any())

    def test_ineligible_values_do_not_affect_center(self):
        a=np.array([0.,.7,1000.])
        w=t.oriented(a,a,np.ones((2,3)),np.array([True,True,False]))
        np.testing.assert_allclose(w,[0.,1.,0.])


if __name__=='__main__':
    unittest.main()
