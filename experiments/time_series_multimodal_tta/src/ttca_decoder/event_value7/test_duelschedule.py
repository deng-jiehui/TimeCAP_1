"""Exposure, paired ablations, role guarding, and refusal semantics."""
import unittest
from unittest.mock import patch
import numpy as np
import value_dueltrial as test
import value_duelorders as a
import value_duelread as b
import value_pairrepair as r


class Schedule(unittest.TestCase):
    def test_support(self):
        q=np.array([0,1,2,-1])
        v=a.match(q,['a','b','a'])
        np.testing.assert_equal(v,[[1,0,1],[0,1,0],[1,0,1],[0,0,0]])
        self.assertEqual(a.match(q,[]).shape,(4,0))

    def test_refusal_and_fee(self):
        x={'one':np.array([4,1,-1,2]),'two':np.array([1,1,-1,-1])}
        keys,mask,c=b.collect(x,4)
        self.assertEqual(keys,[1,2,4])
        self.assertEqual(mask.sum(),4)
        np.testing.assert_equal(c['one'],[2,0,-1,1])
        self.assertFalse(mask[2].any())

    def test_tradeoffs(self):
        aa=set(test.ARMS+test.BASES)
        for groups in (test.primary(),test.further()):
            self.assertTrue({n for p in test.pairs(groups)for n in p}<=aa)
        self.assertEqual(test.MARGINS,21)
        for u in test.GROUPS.values():
            self.assertEqual(len(set(u)),4)
            self.assertTrue(set(u)<=aa)

    def test_exact_label(self):
        self.assertEqual(b.assignment(a.LATE),('',a.LATE,a.BOTH))
        for prefix in ('',a.BLOCK,a.TAG):
            for mode in a.CHECKS:
                target=prefix+(a.CONTRACT if mode==a.OTHER else a.BOTH)
                self.assertEqual(b.assignment(prefix+mode),(prefix,mode,target))
        for k in a.ARMS:self.assertIn(b.assignment(k)[-1],a.ASSIGNED)

    def test_context(self):
        v=dict(t='sample',strategy=a.BOTH,service='issuer',a=1,b=0,index=0,relaxed=0,instant=True)
        z=dict(start=np.array([100,210,310,400]),times=np.array([100,200,300,400]))
        with patch.object(a,'strategies',return_value=[v]),patch.object(a,'terms',return_value=[v]),\
             patch.object(a,'forecast',return_value=(np.array([0,0,0,1]),np.array([1,1,1,0]))):
            permit=a.contexts('sample',z)
            np.testing.assert_equal(a.permit(permit[a.BOTH],(4,1))[:,0],[True,False,False,False])

    def test_deny_alternate_medley(self):
        identities={1:dict(role='LOCAL',key='A',name='site A'),2:dict(role='REFERENCE',key='B',name='site B')}
        with patch.object(r,'other',return_value=['one','two']),patch.object(r,'aliases',return_value=identities),\
             patch.object(r,'allow',return_value={frozenset((1,2)):3}):
            self.assertEqual(r.reconcile('task','one','LOCAL A | REFERENCE B'),('ambiguous','one',-1))
            self.assertEqual(r.reconcile('task','one','NEW find a report'),('outside','one',-1))
            self.assertEqual(r.reconcile('task','one','STOP'),('stop','one',-1))


if __name__=='__main__':unittest.main()
