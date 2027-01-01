"""No outcome, cost or ranking can depend on unobserved, future query rows."""
import unittest
import numpy as np

from value_joincheck import order, scores, SOURCES


class TestJointCheck(unittest.TestCase):
    def test_opposite_copy_skipped(self):
        v=np.array([0.,2.,2.,0.])
        w=np.array([2.,2.,0.,0.])
        x=np.column_stack([v,-v,w,np.zeros(4)])
        self.assertEqual(order(x,np.array([1.,.9,.6,0.]),3),[0,2])

    def test_no_future_ranking(self):
        r=np.random.default_rng(2026)
        x=r.normal(size=(60,4))
        h={'ix':np.arange(48),'p':np.full((48,2),.5),'y':r.integers(2,size=48)}
        ok=np.isfinite(x)
        ok[5:48,2]=False
        after=x.copy()
        after[48:]=1.e7
        for arm in SOURCES:
            a=scores(h,x,ok,arm)
            np.testing.assert_equal(a,scores(h,after,ok,arm))
            self.assertEqual(a[2],0.)


if __name__=='__main__':
    unittest.main()
