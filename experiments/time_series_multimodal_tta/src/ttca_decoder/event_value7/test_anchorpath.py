"""Clock, abstention and measurement checks for the automatic historical replay."""
import unittest
from unittest.mock import patch
import numpy as np
import value_anchorpath as m


class Replay(unittest.TestCase):
    def test_same_cut(self):
        clock=np.arange(m.UNIT+6)
        clock[m.UNIT:m.UNIT+4]=m.UNIT-1
        groups=list(m.cuts(dict(ids=clock,times=clock)))
        self.assertEqual(len(groups),2)
        self.assertLess(clock[groups[0][-1]],clock[groups[1][0]])
        np.testing.assert_array_equal(np.concatenate(groups),np.arange(len(clock)))

    def test_subsets(self):
        p=np.tile([.5,.5],(3,2,1));d=np.arange(2)
        z=dict(p=p,pred=p.argmax(2),ix=d,off=0*p,slope=p*2,ids=d,times=d,end=d+1)
        first=m.subset(z,[0])
        self.assertEqual(first['p'].shape,(3,1,2))
        self.assertEqual(first['pred'].shape,(3,1))
        self.assertEqual(first['end'].tolist(),[1])

    def test_no_past_data(self):
        z=dict(ix=np.array([0]),end=np.array([100]))
        with patch.object(m,'state',return_value=z):
            original,order=m.exception('unknown','fit',z,[0],100)
            self.assertIs(original,z)
            self.assertEqual(order.tolist(),[-1])

    def test_negative_control(self):
        p=np.tile([.3,.7],(3,2,1));d=np.arange(2)
        z=dict(p=p,pred=p.argmax(2),ix=d,off=0*p,slope=p*0+1,ids=d,times=d,end=d+1)
        with patch.object(m,'state',return_value=z),patch.object(m,'informative',return_value=set()):
            a,b,_=m.wave('none','fit',np.arange(2))
        self.assertTrue((b<0).all())
        for z in a:np.testing.assert_array_equal(z['p'],p)


if __name__=='__main__':unittest.main()
