import unittest
import numpy as np
from value_cluepast import alternatives,verify_direction,directed,observe
from value_clueorder import build


class Orders(unittest.TestCase):
    def test_subject_is_not_a_measure(self):
        a=[dict(service=s,subject=u,quantity=q)for s,u,q in
           [('a','one','rate'),('b','one','rate'),('a','one','level'),('a','two','rate')]]
        vals=alternatives(build(a,[True]*4))
        self.assertEqual(vals,{0:(2,3),1:(-1,-1),2:(0,-1),3:(-1,0)})

    def test_order_does_not_flip_on_its_own(self):
        x=np.array([2.,-2.,0.,1.])
        h=np.tile([.04,-.04],(4,1))
        ok,bad=verify_direction([0]*4,[1]*4,h,[1,1,-1,0],x)
        np.testing.assert_equal(ok,[True,False,False,False])
        np.testing.assert_equal(bad,[False,True,False,False])
        z=dict(p=np.tile([.6,.4],(3,4,1)),pred=np.zeros((3,4),int))
        d=dict(shift=np.repeat(h[:,None],3,axis=1),surprise=np.tile(x[:,None],(1,3)))
        out=directed(z,d,[1,1,-1,0],0,1,2)
        np.testing.assert_equal(out['shift'][:,1],h*ok[:,None])
        np.testing.assert_equal(out['shift'][:,2],h*bad[:,None])
        np.testing.assert_equal(out['shift'][:,0],h)

    def test_decline_and_invalid_time(self):
        z=dict(times=np.array([5]),p=np.zeros((1,1,2)),ids=['a'])
        h=dict(stamp=np.array([[4]]),ready=np.ones((1,1),bool),shift=np.ones((1,1,2)))
        d=observe(z,h,np.array([[0,-1]]))
        self.assertFalse(d['shift'][0,1].any())
        h['stamp'][0,0]=5
        with self.assertRaises(AssertionError):observe(z,h,np.array([[0]]))


if __name__=='__main__':unittest.main()
