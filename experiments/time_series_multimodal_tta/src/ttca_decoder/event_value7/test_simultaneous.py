"""Reject leakage while allowing read-only forecasts sharing a publication cutoff."""
from value_simultaneous import validate
from value_specimens import np,pairs,sampling
from value_counterwords import words,cues,TOLD,BLIND,writing
import unittest


class ClockTest(unittest.TestCase):
    def test_tied_issue_clocks(self):
        self.assertEqual(validate(['first','second'],[1,1],[2,3],4),1)
        for ids,c,e in [([0,0],[1,1],[2,3]),([0,1],[1,1],[2,2]),
                    ([0,1],[2,1],[3,3]),([0,1],[1,1],[3,2]),([0,1],[1,1],[2,4])]:
            with self.assertRaises(AssertionError):validate(ids,c,e,4)

    def test_pairs_and_duplicate_publication(self):
        p=np.array([[.1,.9],[.7,.3],[.7,.3],[.1,.9],[.52,.48]])
        u,v,a=pairs(p,np.array([1,0,1,0,1]),1)
        self.assertEqual(set(zip(u.tolist(),v.tolist())),{(0,3),(2,1)})
        np.testing.assert_allclose(a,1.)
        i,k=sampling(dict(hashes=['a','a','b']),{2:0,3:1,4:2})
        self.assertEqual(i.tolist(),[2,4]);self.assertEqual(k.tolist(),[0,2])

    def test_rewrite_is_blind_to_reward(self):
        r={'service':'public/zone',TOLD:{'up':[['word1',1]],'down':[['word2',.5]]},BLIND:[['weather',3.]]}
        self.assertIn('word1',cues(r,TOLD,'up'))
        self.assertNotIn('word1',cues(r,BLIND,'up'))
        self.assertNotIn('word1',writing(r,'rare event'))
        self.assertEqual(words(r[BLIND]),'weather')
