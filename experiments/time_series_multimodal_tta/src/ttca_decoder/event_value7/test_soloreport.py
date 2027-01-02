import unittest
from unittest.mock import patch
import numpy as np
import value_soloarchive as a
import value_soloorders as o
import value_solotrial as s
import value_solounion as u
from value_family import pairs


class OneReport(unittest.TestCase):
    def test_first_available(self):
        # Two reports at the same cutoff have different topics available. One day has no coverage.
        forecast=np.array([[[.1,.2],[.3,.4]],[[np.nan,.25],[.5,np.nan]],[[np.nan,np.nan]]*2])
        w=dict(when=np.array([[4,6],[10,12],[0,0]]),through=np.array([2,11,13]),
               charge=np.array([[3,5],[3,5],[0,0]]))
        seconds=np.array([7,14,21])
        menu=[(0,(0,1)),(1,(1,0))]
        with patch.multiple(a,calendar=lambda t:'sandbox',monitor=lambda c:{**w,a.TRAINED:forecast},
                data=lambda t:dict(times=seconds),catalog=lambda c:dict(time=seconds),
                aligned=lambda t,ix:ix,scope=lambda t:range(2)):
            readings=a.lookup('example',menu,np.arange(3),a.BASE)
        np.testing.assert_equal(readings['x'],[[.1,.4],[.5,.25],[np.nan,np.nan]])
        np.testing.assert_equal(readings['exact'],[[1,1],[0,0],[0,0]])
        np.testing.assert_equal(readings['latest'],[[4,6],[12,11],[0,0]])
        np.testing.assert_equal(readings['bill'],[[3,5],[5,3],[0,0]])
        np.testing.assert_equal(readings['who'],[[0,1],[1,0],[-1,-1]])

    def test_diff(self):
        v=np.array([[2.,np.nan,np.nan],[3.,2.,1.]])
        b=v.copy();b[0,0]+=.05;b[0,1]=.2
        np.testing.assert_equal(a.changed(v,b),[1,1,0])

    def test_event_or_issuer(self):
        menu=[(0,(1,0)),(0,(0,1)),(1,(1,0)),(1,(0,1))]
        bids=np.array([[3,4,5,6],[7,6,5,4],[1,5,0,3]],float)
        actions=np.array([0,3,-1])
        ask=lambda k:o.pin(menu,range(len(menu)),actions,bids,bids,k)
        np.testing.assert_equal(ask(o.EVENT),[1,2,-1])
        np.testing.assert_equal(ask(o.ONLY),[2,1,-1])

    def test_local_mapping(self):
        q={k:np.array([-1,-1])for k in o.ACTIONS}
        used,m=s.layout(q)
        self.assertFalse(used.size)
        np.testing.assert_equal(m[o.DATE],[-1,-1])
        q[o.BENCH]=np.array([300,3]);q[o.AGENT]=np.array([3,-1])
        used,m=s.layout(q)
        np.testing.assert_equal(used,[3,300])
        np.testing.assert_equal(m[o.AGENT],[0,-1])

    def test_unique(self):
        for family in (o.main(),o.secondary(),u.primary()):
            self.assertGreater(len(pairs(family)),1)
        self.assertEqual(len(o.ARMS),len(set(o.ARMS)))
        self.assertTrue(all(name in o.ARMS for _,name in u.arms().values()))


if __name__=='__main__':unittest.main()
