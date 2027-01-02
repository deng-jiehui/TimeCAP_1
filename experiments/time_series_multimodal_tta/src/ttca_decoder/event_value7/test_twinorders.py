import unittest
import numpy as np
from unittest.mock import patch
import value_twinorders as t
import value_twintrial as suite
import value_twinfactor as f

class TwinOrders(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(len(set(t.ARMS)),len(t.ARMS))
        self.assertTrue(set(f.ORDER)<=set(t.ARMS))
        self.assertTrue(set(f.ORDER)<=set(j for row in suite.primary()for j in row.split(',')))
        self.assertTrue(set(t.SCHEME)<=set(t.ARMS))

    def test_rank(self):
        r=dict(arm=t.BOTH,choices=[0,1],order=[2,0],single=[1,2],direction='higher',a=0,b=1)
        with patch.object(t,'matrix',return_value=np.arange(6).reshape(3,2)):
            self.assertEqual(t.rank('p',r,t.BOTH),[4,0])
            self.assertEqual(t.rank('p',r,t.SINGLE),[2,4])
            self.assertEqual(t.rank('p',r,t.ONLY),[4])
            self.assertEqual(t.rank('p',r,t.NO_REWRITE),[0,2])
            self.assertEqual(t.rank('p',r,t.BOTH_SIGNS),[4,5,0,1])
            self.assertEqual(t.rank('p',r|dict(order=[]),t.NO_REWRITE),[])

    def test_merged(self):
        rows=[dict(slot=j,codes=z,method=t.BOTH)for j,z in enumerate(([1,2,3],[3,2],[2]))]
        h=t.labelled(rows,5,t.BOTH)
        self.assertEqual(h['value'],[0.,1.,1.,1.,0.])
        self.assertEqual(h['first'],[-1,0,2,1,-1])

    def test_previous_opportunities(self):
        n=t.ENOUGH*2
        p=np.tile([.5,.5],(n,1))
        allowed=np.arange(n)<n//2
        paired=np.column_stack((allowed,~allowed))
        h=dict(cal=p,gain=np.where(paired,-.1,.2),delta=np.zeros((n,2)),can=paired,active=np.ones((n,2),bool))
        a,_=t.price(h,p[:2])
        self.assertFalse(a.any())
        b,_=t.price(h,p[:2],matched=False)
        self.assertTrue((b>0).all())

if __name__=='__main__':
    unittest.main()
