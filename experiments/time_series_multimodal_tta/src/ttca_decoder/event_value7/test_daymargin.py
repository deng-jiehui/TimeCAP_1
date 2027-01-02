import unittest
import numpy as np
from value_daymargin import margin,orientation,PROB,LEAD,MARGIN


class Ranking(unittest.TestCase):
    def test_challenger_changes(self):
        s=np.array([[.7,.2,.1],[.1,.3,.6]])
        np.testing.assert_allclose(margin(s,np.array([0,1])),[.5,-.3])

    def test_decision_can_differ_from_probability(self):
        z=dict(p=np.tile([.4,.6],(3,2,1)),off=np.tile([.4,0.],(3,2,1)),
               slope=np.ones((3,2,2)),pred=np.zeros((3,2),int))
        v,w=orientation(z,np.array([[[.1,-.1]],[[0.,0.]]]))
        np.testing.assert_equal(w,[True,True])
        np.testing.assert_equal(v[PROB][:,0],[-1,0])
        np.testing.assert_equal(v[LEAD][:,0],[1,0])
        np.testing.assert_equal(v[MARGIN][:,0],[1,0])


if __name__=='__main__':unittest.main()
