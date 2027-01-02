import unittest
import numpy as np
import value_queryauction as b
import value_queryfactor as scores
import value_querytrial as suite
from unittest.mock import patch


class ScopedSearch(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(len(b.ARMS),len(set(b.ARMS)))
        self.assertTrue(set(scores.ORDER)<=set(b.ARMS))
        self.assertTrue(set(scores.ORDER)<=set(j for row in suite.primary()for j in row.split(',')))

    def test_commitment(self):
        named=dict(proposed=7,intended=11,informed_match=7,informed_success=True)
        self.assertEqual(b.matched(named),11)
        stale=named|dict(informed_match=1)
        self.assertRaises(AssertionError,b.matched,stale)
        self.assertEqual(b.matched(stale|dict(informed_success=False)),-1)

    def test_per_service(self):
        v=dict(t='case',service=3)
        with patch.object(b.planner,'archive',return_value={3:[7,8],4:[0]}),patch.object(b,'score',return_value=[8,7]):
            self.assertEqual(b.direct(v,set()),8)
            self.assertEqual(b.direct(v,{8}),7)
            self.assertEqual(b.direct(v,{7,8}),-1)

    def test_same_day(self):
        m=dict(fields=[dict(category='prices'),dict(category='report'),dict(category='prices')],
               actions=[dict(measure=i//2,a=0,b=1)for i in range(6)])
        a=np.array([[.3,0.,3.,.1,.4,0.],[.3,.5,3.,2.,1.,.3]])
        with patch.object(b,'menu',return_value=m),patch.object(b,'codes',return_value=np.arange(6).reshape(3,2)):
            o=b.control('case',a,a,np.array([0,-1]))
            np.testing.assert_equal(o[b.WITHIN],[4,-1])
            np.testing.assert_equal(o[b.SAME],[0,-1])
            np.testing.assert_equal(o[b.REVERSE],[1,-1])

if __name__=='__main__':
    unittest.main()
