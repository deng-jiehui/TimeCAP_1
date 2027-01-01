"""Checks for post-refusal training credit."""
import unittest
import numpy as np
from value_executed import settled,recalibrate,ENOUGH


class Pricing(unittest.TestCase):
    def test_embargo(self):
        cut=np.arange(19)
        older=[(i.tolist(),j.tolist())for i,j in settled(dict(cut=cut,end=cut+4),8)]
        self.assertEqual(older[1][0],list(range(4)))
        self.assertEqual(older[2][0],list(range(12)))
        self.assertEqual(older[2][1],[16,17,18])

    def test_refusal_is_zero(self):
        shape=(ENOUGH+2,2)
        a=np.ones(shape,bool)
        data=dict(active=a,brier=np.ones(shape),net=np.ones(shape))
        meta=dict(memo=data,weights=np.ones((4,shape[0])))
        keep=a.copy()
        keep[:,0]=False
        x=recalibrate(meta,keep)
        self.assertTrue((x['earned'][:,0]==0.).all())
        self.assertTrue((x['earned'][:,1]>0.).all())
        self.assertTrue((data['brier']==1.).all())
        a[0,1]=False
        with self.assertRaises(AssertionError):recalibrate(meta,keep)
