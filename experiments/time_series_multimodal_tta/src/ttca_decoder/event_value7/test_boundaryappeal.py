import unittest
from unittest.mock import patch
import numpy as np
import value_boundaryappeal as a
import value_boundaryorders as b
import value_boundaryround as r


class Correction(unittest.TestCase):
    def setUp(self):
        self.catalog=[dict(topic='A +/-0.5% lower ratio'),dict(topic='A +/-1% lower ratio')]
        self.entry=dict(arm=b.FACTUAL,status=b.READY,query=self.catalog[1]['topic'],term=0,
                        yes=False,hard=False,topic=self.catalog[0]['topic'],reason='proxy',action='search')

    def test_override_is_literal(self):
        g=a.audit(self.entry,self.catalog)
        self.assertTrue(g['exact'] and g['yes'])
        self.assertFalse(g['hard'])
        self.assertEqual(g['term'],1)
        for text in ('A +/-2% lower ratio','A +1% lower ratio','A lower ratio','A +/-1% upper ratio'):
            self.assertFalse(a.audit(dict(self.entry,query=text),self.catalog)['yes'])

    def test_words_do_not_discard_strike(self):
        words=dict(self.entry,query='A lower ratio',arm=b.MAIN,yes=True)
        trial=a.verified({b.FACTUAL:self.entry,b.MAIN:words},self.catalog)
        self.assertEqual(trial[b.MAIN]['term'],1)
        self.assertEqual(trial[b.MAIN]['action'],'lost_constraint')
        self.assertEqual(trial[b.MAIN]['arm'],b.MAIN)

    def test_fixed_catalogue(self):
        self.assertIn('No funding',a.review(a.audit(self.entry,self.catalog),np.array([1.,0.])))
        self.assertIn('Eligible',a.review(a.audit(self.entry,self.catalog),np.array([0.,1.])))
        self.assertIn('declined',a.review(dict(status=b.IDLE),None))

    def test_counterfactual_shows_same_packet(self):
        q=dict(previous=self.entry,intro=['Date unknown.'],rejection='No match.',alternatives=[
            dict(fact='Candidate A',n=120,net=4.,a=1.,b=-1.)])
        prompts=[a.encode(q,k)for k in a.OUTCOMES]
        for text in prompts:
            self.assertIn('No match.',text)
            self.assertIn('Candidate A',text)
            self.assertIn(self.entry['query'],text)
        self.assertIn('net fixes +4.0',prompts[0])
        self.assertNotIn('net fixes',prompts[1])
        self.assertIn('net fixes -4.0',prompts[2])


class Primary(unittest.TestCase):
    def test_decomposition(self):
        n=4;allowed=np.ones(n,bool)
        table=np.asarray([[1.,0.],[1.,1.],[1.,0.],[1.,1.]])
        def proposal(term,status=b.READY):
            return dict(arm='test',status=status,term=term,yes=term>=0,hard=term>=0,
                        query='test',reason='',exact=False,action='search')
        items={0:proposal(0),1:proposal(1),2:proposal(1),3:proposal(-1,b.IDLE)}
        words={i:{k:v for k in b.NAMES}for i,v in items.items()}
        q,_,_=b.assemble(allowed,words,table,table)
        detail=[]
        v=r.adjust(q,{0:1,1:2,2:1,3:2},words,words,words,table,detail)
        self.assertEqual([i['group']for i in detail],
                [r.SELECTION,r.CHANGED,r.REJECT,r.ABSTAIN])
        np.testing.assert_array_equal(v[r.HOLD],[0,0,0,-1])
        np.testing.assert_array_equal(v[b.MATCH],[0,0,-1,-1])
        np.testing.assert_array_equal(v[r.ASK],[0,1,-1,-1])
        self.assertEqual(len(r.pairs(r.effects())),33)


if __name__=='__main__':unittest.main()
