"""Checks that a query/no-query decision only needs information known before search."""
import unittest
import numpy as np
import value_linguist as vocab
import value_lexbid as actions


class Language(unittest.TestCase):
    def test_association_swaps_frequency_at_identical_prior(self):
        p=np.full((6,2),.5)
        y=np.array([1,1,1,0,0,0])
        x=np.array([[1,0,0],[0,1,0],[1,0,0],[0,0,1],[0,1,0],[0,0,1.]])
        s=vocab.association(x,p,y,1)
        self.assertEqual(list(np.sign(s)),[1,0,-1])
        np.testing.assert_array_equal(s,-vocab.association(x,p,y,0))
        np.testing.assert_array_equal(vocab.association(x,p,y*0,1),np.zeros(3))

    def test_associations_not_repeating_and_unknown_can_abstain(self):
        unit=np.array([[1,1,0,.8],[0,0,1,.6]])
        names=('alpha','red','beta','green')
        self.assertEqual(vocab.neighbors(['alpha'],names,unit,3),('red','green'))
        self.assertEqual(vocab.neighbors(['unknown'],names,unit,3),())
        self.assertEqual(list(vocab.topics_for(np.array([4,3,1,0]),unit,2)),[0,2])

    def setUp(self):
        self.z=dict(ix=np.arange(3))
        self.h=dict(keys=[dict(channel=k)for k in ('press','press','votes','votes')],
            tags=[(0,None,'press'),(1,None,'votes')],grid={'a':np.array([[0,1,1],[2,3,3]])})
        s=np.array([[2.,1.,3.,3.],[0.,0.,0.,0.],[2.,1.,3.,8.]])
        self.meta=dict(p=np.full((3,2),.5),conditional=s,raw=s)
        self.reach=np.ones_like(s,dtype=bool)
        self.reach[-1,-1]=False

    def test_search_value_reach_and_ties(self):
        got=actions.decide(self.h,self.z,self.meta,self.reach,'a',vocab.LLM)
        np.testing.assert_array_equal(got,[2,-1,-1])

    def test_forced_dates_and_services(self):
        got=actions.decide(self.h,self.z,self.meta,self.reach,'a',vocab.LLM,np.array([0,-1,2]))
        np.testing.assert_array_equal(got,[0,-1,3])

    def test_no_bid_on_stopped_topic(self):
        self.h['grid']['a'][1]=-1
        self.h['grid']['a'][0,2]=-1
        got=actions.decide(self.h,self.z,self.meta,self.reach,'a',vocab.LLM)
        np.testing.assert_array_equal(got,[0,-1,0])
        self.h['grid']['a'][0]=-1
        got=actions.decide(self.h,self.z,self.meta,self.reach,'a',vocab.LLM)
        np.testing.assert_array_equal(got,[-1,-1,-1])

    def test_match_refuses_any_missing_return(self):
        spent={'press':np.array([1,0,1]),'extra':np.array([1,1,0])}
        np.testing.assert_array_equal(actions.matched(spent,list(spent)),[1,0,0])


if __name__=='__main__':
    unittest.main()
