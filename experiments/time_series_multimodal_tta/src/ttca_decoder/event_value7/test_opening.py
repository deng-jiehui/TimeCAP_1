"""Evidence access and chronology invariants. The fixtures are synthetic, with no outcome data."""
from value_literal import literal
from value_dispatch import parse,NUMBER,line_data
from value_opening import action,choose,np
from value_incremental import prior_views,grounded
from unittest.mock import patch
import unittest


def fixture():
    p=np.full((3,4,2),[.3,.7])
    z=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p),
           wording=np.array([['question'],[''],['no match'],['unmeasured']]),
           doc=np.array([['one'],[''],[''],['other']]))
    facts=dict(matched=np.array([[True],[False],[False],[False]]),
           prior=np.zeros((4,1),bool),direction=np.full((4,1,2,2),[1.,-1.]))
    return z,facts


class Decisions(unittest.TestCase):
    def test_recover_only_shown_precision(self):
        text='notice. change: 0.12346.'
        row=dict(origin=NUMBER,stream='quotes',columns=['change'],measurements=[.123456782],
                 body=text,ranges=[[0,len(text)]])
        self.assertEqual(literal(row),{'change':.12346})
        with self.assertRaises(AssertionError):literal(dict(row,measurements=[.1]))
        self.assertEqual(line_data('hello: -\nwind: 1 - 4')['wind change'],3.)

    def test_same_clock(self):
        a,t=prior_views(np.array([[1.],[2.],[3.]]),np.array([7,7,9]),np.array([3,4,8]))
        self.assertTrue(np.isnan(a[:2]).all())
        self.assertEqual(a[2,0],2.)
        np.testing.assert_array_equal(t,[0,0,4])

    def test_request_stages(self):
        z,facts=fixture()
        a=action(z,0,facts,'direction')
        np.testing.assert_array_equal(a['request'][0],[0,-1,0,0])
        np.testing.assert_array_equal(a['observed'][0],[True,False,False,True])
        np.testing.assert_array_equal(a['step'][0],[1.,0.,0.,0.])
        self.assertFalse(np.array_equal(z['p'],a['p']))
        for extra in [dict(accept=False),dict(rows=False),dict(variant='prior')]:
            b=action(z,0,facts,'direction',**extra)
            self.assertFalse(b['step'].any())
            np.testing.assert_array_equal(z['p'],b['p'])
        self.assertTrue(action(z,0,facts,'direction',accept=False)['asked'].all())
        self.assertFalse(action(z,0,facts,'direction',rows=False)['asked'].any())
        self.assertFalse(action(z,-1,facts,'direction')['asked'].any())

    def test_passage_matches(self):
        row=dict(doc=np.array(['one']),seen=np.array([[False,True]]),times=np.array([[0,1]]),expected=np.zeros((1,2)),reference=np.zeros(2),**{k:np.zeros((1,2,2))for k in ('direction','innovation','overlap','forecast')})
        with patch('value_incremental.ledger',return_value={'kind':row}),\
             patch('value_incremental.source_free',return_value=dict(ids=['index'],p=np.array([[[.1,.9]]]))),\
             patch('value_incremental.library',return_value=dict(facts={'one':dict(text='specified',source='kind')})):
            with self.assertRaises(AssertionError):grounded('item','fit',np.array([['one']]),np.array([['other']]))
            self.assertFalse(grounded('item','fit',np.array([['untouched']]),np.array([['specified']]))['matched'].any())


if __name__=='__main__':unittest.main()
