import unittest
import numpy as np
from value_dayreceipts import differences,single,DETAIL


class Decisions(unittest.TestCase):
    def setUp(self):
        self.p=dict(p=np.full((3,5,2),.5),pred=np.zeros((3,5),int))
        self.trace={k:np.zeros(5,int)for k in ('slots','cost','seen','failed','hits','chosen')}
        self.trace.update(q=np.arange(5),token=np.array(list('abcde')),seen=np.ones(5,bool))

    def test_different_text_but_same_prediction(self):
        h=self.trace|dict(token=np.array(list('abfde')))
        a=differences(self.p,self.p,self.trace,h,True)
        self.assertEqual(a['different_prompt'],1)
        self.assertEqual(a['different_p'],0)
        h['q']=np.full(5,-1)
        with self.assertRaises(AssertionError):differences(self.p,self.p,self.trace,h,True)

    def test_undocumented_change_is_invalid(self):
        h=self.trace|{k:np.zeros(5,bool)for k in (*DETAIL,'flip','incidental','outside','specific','words')}
        h['flat'][:]=True
        self.assertEqual(single(self.p,h,self.p)['same_after_order'],5)
        other=dict(p=self.p['p'].copy(),pred=self.p['pred'])
        other['p'][0,0]=[.7,.3]
        with self.assertRaises(AssertionError):single(self.p,h,other)


if __name__=='__main__':unittest.main()
