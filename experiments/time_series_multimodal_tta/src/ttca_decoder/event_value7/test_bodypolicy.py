"""No exposure from an abstention or an unobserved case."""
import unittest
import numpy as np
from value_bodypolicy import counts,decisions,admission,assign,catalogue,RAW,MISTAKE


class TestBodyPolicy(unittest.TestCase):
    def test_count_once(self):
        a=np.array([[3,3,9,8],[-1,-1,-1,3],[1,1,1,-1]])
        np.testing.assert_equal(counts([0,1,2],a),np.array([[.5,0,.5,0],[0,0,0,0],[1,0,0,0]]))

    def test_one_gate(self):
        d=np.array([[-1,1,1],[1,1,-1]])
        stats=dict(direction=d,brier=np.array([[.2,.2,.2],[.2,.2,.2]]),net=np.array([[0,0,1],[-1,0,0]]))
        permit=admission(stats,np.array([[1.,1.,0.],[1.,0.,0.]]))
        np.testing.assert_array_equal(permit,[True,False])
        np.testing.assert_array_equal(decisions(permit,d),d<0)
        self.assertFalse(decisions(permit,np.zeros((1,2))).any())

    def test_price_and_forced(self):
        valid=np.array([True,False,True])
        score=np.array([[0.,0.],[2.,0.],[0.,1.]])
        emergency=np.array([[0.,1.],[0.,1.],[1.,0.]])
        result,forced=assign([0,1],valid,score,emergency)
        np.testing.assert_equal(result,[-1,-1,1]);np.testing.assert_equal(forced,[1,-1,1])
        self.assertFalse((assign([],valid,score,emergency)[0]>=0).any())

    def test_machine_keeps_exact_tie(self):
        groups=catalogue([dict(author=k,status='search')for k in [MISTAKE,RAW]])
        r,_=assign(groups['both'],np.array([True]),np.ones((1,2)),np.ones((1,2)))
        self.assertEqual(r[0],1)
        rejected=catalogue([dict(author=MISTAKE,status='stop')])
        self.assertEqual(rejected['agent'],[])


if __name__=='__main__':unittest.main()
