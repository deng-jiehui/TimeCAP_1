import unittest
import numpy as np
import value_broadcastreplica as b
from unittest.mock import patch


class TestStation(unittest.TestCase):
    def test_alternatives(self):
        self.assertEqual(b.ALTERNATE[:-1],b.INVENTORY)
        self.assertEqual(b.PROVIDERS[:-1],b.INVENTORY)
        self.assertNotEqual(b.WIRE,b.PROVIDERS[-1])
        self.assertEqual(len(b.pairs(b.comparisons())),36)

    def test_explicit_swap(self):
        seen=[]
        def fake(*args):
            seen.append(args[-1])
        def ask(t,z,h,book,policies,stations):
            b.receipt.desk(h)
            b.receipt.desk(z,b.REFERENCE,stations)
            return {},None,{b.FULL:None}
        with patch.object(b,'grid',ask),patch.object(b.receipt,'desk',lambda x,r=b.REFERENCE,s=b.PROVIDERS:seen.append(s)),patch.object(b,'desk',fake):
            for swap,channels in [(True,b.ALTERNATE),(False,b.ALTERNATE),(False,b.INVENTORY)]:
                b.apply(None,None,None,None,{},channels,swap)
        self.assertEqual(seen,[b.PROVIDERS,b.ALTERNATE,b.ALTERNATE,b.ALTERNATE,b.INVENTORY,b.INVENTORY])

    def test_bad_arm_alignment(self):
        with self.assertRaises(AssertionError):
            b.apply(None,None,None,None,{},b.INVENTORY,True)

    def test_zero_credit(self):
        p=np.array([[.2,.8],[.64,.36]])
        z={'p':p[None],'pred':p.argmax(1)[None]}
        b0,a0=b.forecast(z)
        book=([],[],{'gain':np.empty((0,0))})
        r=b.bids(z,None,book,{'a':a0,'b':b0})
        for x in b.REGIMES:np.testing.assert_equal(r[x],[-1,-1])


if __name__=='__main__':unittest.main()
