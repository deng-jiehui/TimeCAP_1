import unittest
import numpy as np
from value_eventclock import interval
from value_dailyoffers import rank,select
from value_dailyvoice import clip,strength,clean_slate,MAXIMUM
from value_dailyfactor import contrasts
from value_family import pairs


class TestDaily(unittest.TestCase):
    def test_same_cutoff(self):
        self.assertFalse(interval(11,11,np.array([0,7,11,33])).any())
        np.testing.assert_array_equal(interval(7,11,np.array([0,7,11,33])),[False,True,False,False])
        with self.assertRaises(AssertionError):interval(11,7,np.array([1]))

    def test_latest_doc(self):
        d=dict(X=np.array([[1.,0.],[0.,1.],[1.,0.],[0.,1.]]),
               ix=np.arange(4),first=np.array([0,1,1,3,4]),when=np.array([1,3,4,1]),
               owner=np.array([12,2,1,13]),cut=np.array([2,2,5,7]),planned=np.array([0,0,1,1],bool))
        query=np.array([[1.,0.],[0.,1.],[np.nan,np.nan]])
        newer=rank(d,query,True);old=rank(d,query,False)
        np.testing.assert_equal(newer,[[0,0,-1],[-1,-1,-1],[2,1,-1],[3,3,-1]])
        np.testing.assert_equal(old,[[0,0,-1],[-1,-1,-1],[1,1,-1],[-1,-1,-1]])
        terms=clean_slate(d)
        self.assertFalse(d['planned'][terms[terms>=0]].any())
        self.assertFalse(np.any(terms[1]>=0))
        np.testing.assert_array_equal(select(np.ones((3,1)),np.array([5,7,7]),np.array([1,3,2])),[2])

    def test_scalar_response(self):
        p=np.ones((60,2))*.5
        a=np.tile([-.2,.2],(60,2,1))
        w=np.ones((60,2))*.5
        y=np.ones(60,int)
        n,rms,s=strength(p,y,a,w)
        self.assertEqual(n,60)
        self.assertGreater(s,0.)
        self.assertAlmostEqual(rms,np.sqrt(.08))
        self.assertEqual(strength(p,1-y,a,w)[-1],0.)
        self.assertEqual(strength(p,y,np.zeros_like(a),w)[-1],0.)
        self.assertTrue(np.all(abs(clip(89.*a))<=MAXIMUM+1.e-10))
        self.assertFalse(clip(np.zeros_like(a)).any())

    def test_preregistered(self):
        a=contrasts()
        self.assertIn(('strict_both','strict_machine'),pairs(a['readers']))
        self.assertIn(('strict_both','strict_paired'),pairs(a['readers']))
        self.assertIn(('strict_agent','strict_agent_removed'),pairs(a['readers']))
        self.assertIn(('strict_agent_purchase_revised_common','strict_agent_purchase_initial_common'),pairs(a['terms']))


if __name__=='__main__':unittest.main()
