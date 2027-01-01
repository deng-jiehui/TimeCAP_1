"""Tests of selective substitution, support and unchanged requests."""
import unittest
import numpy as np
from value_demands import (controls,feedback,RARE,COMMON,RESIDUAL,RANK,ACCEPT)
from value_requireindex import router,PLAIN,CROWD,DESK
from value_needprice import earns,pairs,ENOUGH
from value_needbid import pin,ACTIVE,ROOT,MANDATORY


class Binding(unittest.TestCase):
    def test_statistical_reference(self):
        names=['first','second','third','fourth']
        m=controls(names,[0,6,14,9],np.array([[80.,0],[1,0],[0,1],[0,-3]]))
        self.assertEqual(m,{COMMON:'third',RARE:'second',RESIDUAL:'fourth'})
        scores=feedback(np.ones((4,2)),np.ones((4,3)))
        np.testing.assert_array_equal(scores,np.zeros((2,3)))

    def test_avoid_duplicate_request(self):
        keys=[dict(channel=CROWD,side=PLAIN,words=['rates','cuts']),
              dict(channel=CROWD,side=PLAIN,words=['cuts']),
              dict(channel=DESK,side=PLAIN,words=['rain'])]
        out,route=router(keys,{str(i):{RANK:dict(status=ACCEPT,anchor=w)}
                                for i,w in enumerate(('cuts','cuts','rain'))})
        self.assertFalse(out)
        np.testing.assert_array_equal(route[RANK],[1,1,2])
        self.assertEqual(pairs(route),[(0,1)])

    def test_local_harm_veto(self):
        a=np.ones((ENOUGH,1))
        old=np.zeros_like(a)
        packet=dict(new_active=a,old_brier=old,old_net=old.copy(),new_brier=a.copy(),new_net=old.copy())
        w=np.vstack((a.T,np.eye(ENOUGH)[0]))
        np.testing.assert_array_equal(earns(packet,w),[[True],[True]])
        packet['new_net'][:2,0]=[-1,1]
        np.testing.assert_array_equal(earns(packet,w),[[True],[False]])
        packet['new_active'][0,0]=0.
        self.assertFalse(earns(packet,w).any())

    def test_cannot_newly_ask(self):
        a=np.array([-1,0,0,1])
        g=dict(parent=[0],child=[2])
        m=pin(a,np.array([[1],[0],[1],[1]]),g,{RANK:np.array([2,-1])})
        np.testing.assert_array_equal(m[ACTIVE+'_'+RANK],[-1,0,2,1])
        np.testing.assert_array_equal(m[MANDATORY+'_'+RANK],[-1,2,2,-1])
        np.testing.assert_array_equal(m[ROOT],[-1,0,0,1])


if __name__=='__main__':unittest.main()
