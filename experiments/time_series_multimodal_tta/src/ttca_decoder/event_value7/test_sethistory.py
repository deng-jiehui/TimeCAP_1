"""Synthetic checks for identity, chronological alignment, exchangeable feedback and query translation."""
import unittest
from unittest.mock import patch
import numpy as np
import value_sethistory as old
import value_setrevise as teach
import value_setdirect as match
import value_setledger as ledger


class HistoryTest(unittest.TestCase):
    def test_canonical(self):
        for s in ('RATE 1 IF @risk>0','RATE (@risk>0)','MEAN (1 if @risk>0 else 0)'):
            self.assertEqual(old.normalize(old.PAPER,s).text(),'rate @risk>0')
        self.assertIsNone(old.normalize(old.PAPER,'MEAN(2 IF @risk>0 ELSE 0)'))
        self.assertIsNone(old.normalize(old.PAPER,'RATE 1 IF @risk'))
        self.assertIsNone(old.normalize(old.PAPER,'RATE (incorrect>0)'))
        self.assertIsNone(old.normalize(old.POINT,'RATE (@wind>0)'))

    def test_reject_without_topic(self):
        r=dict(kind=old.PAPER,generated='rate (@wind>0)',topic='STOP.')
        self.assertFalse(old.identifier(r))
        self.assertEqual(old.identifier(r|dict(topic='reports of strong wind')),'news rate @wind>0')

    def test_permutation(self):
        ids=['ab','c','d','e','f','g','h']
        j=np.array([1,2,5,6])
        a=teach.uncorrelated(ids,j,'fixed')
        np.testing.assert_array_equal(sorted(a),j)
        self.assertTrue((j!=a).all())
        np.testing.assert_array_equal(teach.uncorrelated(ids,j,'fixed'),a)
        np.testing.assert_array_equal(teach.uncorrelated(ids,[2],'fixed'),[2])

    def test_rotation_no_treatment_leak(self):
        v=dict(history=dict(value=np.array([[3.,2.],[0.,1.]])),names=['news mean @war','news mean size'],
               prior=dict(ix=np.arange(2)),counts=[8,2],permutation=[1,0],
               raw=np.array([[3.5,6.,7.,1.],[-2.,-3.,2.,5.]]))
        names=[teach.describe(v,0,arm)for arm in teach.ARMS]
        self.assertIn('Loss saved +3.500',names[0])
        self.assertIn('Loss saved -2.000',names[2])
        self.assertNotIn('Loss saved',names[1])
        self.assertEqual(len(set(v.split('. ')[0]for v in names)),1)

    def test_chronological_join(self):
        x={v:np.ones((7,1))for v in (*ledger.LEARNED,*ledger.POINTS)}
        x.update({v:np.arange(7)for v in ledger.ALIGNED})
        y={k:v.copy()for k,v in x.items()}
        y['brier']*=-2.
        n,z=ledger.join((['a'],x),(['b'],y))
        self.assertEqual(n,['a','b'])
        np.testing.assert_array_equal(z['brier'][:,1],-2.*np.ones(7))
        with self.assertRaises(AssertionError):ledger.join((['a'],x),(['a'],y))
        y['through']+=1
        with self.assertRaises(AssertionError):ledger.join((['a'],x),(['b'],y))

    def test_direct_matches_same_service(self):
        a='news rate @rain>0';b='news mean @dry'
        topics=[dict(kind='news',topic='rain and clouds',t='t'),dict(kind='news',topic='STOP',t='t')]
        lookup={match.signature(match.text(topics[0])):np.array([1.,0.]),
                match.signature(match.definition(a)):np.array([1.,0.]),
                match.signature(match.definition(b)):np.array([0.,1.])}
        q,r=match.pair(topics,dict(t=dict(news=[b,a])),lookup)
        self.assertEqual(q['nearest'],a);self.assertEqual(q['second'],0)
        self.assertEqual(r['nearest'],'')
        self.assertIn('occurrences',match.definition(a))
        self.assertIn('late',match.definition('industry std lateedge'))

    def test_loss_can_veto_modification(self):
        n=64
        h=dict(active=np.ones((n,2),bool),sign=np.ones((n,2)),numerator=np.tile([-1.,1.],(n,1)),
               denominator=np.ones((n,2)))
        np.testing.assert_array_equal(old.amounts(h),[[0.,0.],[0.,1.]])
        np.testing.assert_array_equal(old.choose(np.array([[0.,0.],[0.,1.]])),[-1,1])


if __name__=='__main__':unittest.main()
