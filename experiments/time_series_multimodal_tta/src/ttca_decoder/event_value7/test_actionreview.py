import unittest
from unittest.mock import patch
import numpy as np
import value_actionplan as p
import value_actionreview as a
from value_family import pairs


class Selection(unittest.TestCase):
    def offered(self):
        items=[dict(j=j,mode=mode,benefit=price,checked=price,verified=3)
            for j,mode,price in [(1,'dynamic',.1),(3,p.DRAFT,-.2)]]
        seed=np.array([[.8,-.5],[-.2,-.1],[.1,.5]])
        d=np.repeat(seed[:,:,None],2,-1)
        x={k:d for k in (p.SELECTION,p.FIX,p.ANONYMOUS,p.PERMUTE,p.RAW)}
        return p.choices(items,x,np.array([0.,-.1]))[0]

    def test_stop_and_equal_price(self):
        q=self.offered()
        self.assertEqual(q[p.SELECTION].tolist(),[1,-1,3])
        self.assertEqual(q[p.REFUSE].tolist(),[1,3,3])
        self.assertEqual(q[p.BUY].tolist(),[1,1,3])
        self.assertEqual(q[p.TRANSFER].tolist(),[1,1,1])
        self.assertEqual(q[p.MATCH+p.TRANSFER].tolist(),[1,-1,1])
        self.assertEqual(q[p.EXCLUDE].tolist(),[1,-1,1])
        for k in p.EXACT:np.testing.assert_array_equal(q[p.SELECTION]>=0,q[p.MATCH+k]>=0)

    def test_missing_not_ignored(self):
        q={k:u[:,None]for k,u in self.offered().items()}
        g={'seen':np.array([[False,True,True,False]])}
        d=a.additional(q,g)
        self.assertEqual(d[a.PAIRED].ravel().tolist(),[1,-1,1])
        self.assertEqual(d[a.HIT].ravel().tolist(),[1,-1,-1])
        self.assertEqual(d[a.AUTO_HIT].ravel().tolist(),[1,-1,-1])
        self.assertEqual(d[p.SELECTION].ravel().tolist(),[1,-1,3])
        self.assertEqual(d[a.REDACT].ravel().tolist(),[1,-1,3])

    def test_separate_requests_use_shared_prior(self):
        plan=np.array([[1,0],[0,1],[1,0]])
        z={'pred':np.zeros_like(plan)}
        def simulate(base,q,*args):
            self.assertIs(base,z)
            return {k:np.broadcast_to(q,plan.shape).copy()for k in a.FIELDS},None
        with patch.object(a,'strict'),patch.object(a,'prediction',side_effect=simulate)as called:
            all_=a.propagate(z,plan,None,None,'trained')
            self.assertEqual(called.call_count,2)
            np.testing.assert_array_equal(all_['request'],plan)

    def test_declared(self):
        expected=(*a.ARMS,*a.EXTRA_ARMS,*a.CHAIN,*a.BENCHMARKS)
        self.assertEqual(len(expected),len(set(expected)))
        self.assertEqual(set(expected),{k for pair in pairs(a.effects())for k in pair})


if __name__=='__main__':unittest.main()
