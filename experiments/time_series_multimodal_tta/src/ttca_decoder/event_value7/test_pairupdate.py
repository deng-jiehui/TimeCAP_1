import unittest

import numpy as np
import value_pairindex as search
import value_pairupdate as evolve


class Rollouts(unittest.TestCase):
    def test_use_prior_issue_clock_not_its_forecast(self):
        d=dict(slots=np.array([1]),time=np.array([30]),old=np.array([[.1,.2]]),
               clocks=np.array([40]),pos=np.array([0]))
        after,before=search.release_times(d,[{},dict(time=30,old=20)])
        self.assertEqual(before.tolist(),[20])
        self.assertEqual(after.tolist(),[30])
        with self.assertRaises(AssertionError):search.release_times(d,[{},dict(time=30,old=30)])
        with self.assertRaises(AssertionError):search.release_times(d,[{},dict(time=40,old=20)])

    def test_no_price_no_search(self):
        menu=dict(best=dict(price=0.),other=dict(price=0.))
        self.assertEqual(evolve.tournament(menu),evolve.SILENT)
        menu['other']['price']=.05
        self.assertEqual(evolve.tournament(menu),'other')

    def test_adverse_flips_veto_retrieval(self):
        n=search.ENOUGH
        old=dict(brier=np.ones(n),net=-np.ones(n),active=np.ones(n,bool),seen=np.ones(n,bool),index=np.arange(n))
        self.assertEqual(search.total(old,np.ones(n,bool))['price'],0.)
        old['net'][:]=1.
        self.assertGreater(search.total(old,np.ones(n,bool))['price'],0.)
        self.assertEqual(search.total(old,np.arange(n)>0)['price'],0.)

    def test_rank_empty_dates_and_equal_scores(self):
        b=dict(ix=np.arange(4),ptr=[0,2,2,4,5],pos=np.array([0,0,2,2,3]))
        self.assertEqual(search.order(b,np.array([1,1,0,1,1])).tolist(),[0,-1,3,4])
        self.assertEqual(search.query_results(b,dict(status='stop'),{}).tolist(),[-1]*4)

    def test_identical_evidence_replayed(self):
        p=np.tile([.4,.6],(3,3,1))
        z=dict(p=p,off=np.zeros_like(p),slope=np.ones_like(p),pred=p.argmax(-1))
        b=dict(z=z,d=dict(new=np.array([[.6,-.6],[.6,-.6]])),ptr=np.array([0,2,2]),
             ix=np.array([0,2]),pos=np.array([0,0]),weight=np.full(2,.5),y=np.array([0,0]))
        a=search.effect(b,'new',np.array([1,-1]))
        self.assertEqual(a['net'].tolist(),[1.,0.])
        self.assertEqual(a['brier'][1],0.)
        for q in [search.effect(b,'new',np.array([0,-1]),pool=k)for k in (True,False)]:
            np.testing.assert_array_equal(a['brier'],q['brier'])
        with self.assertRaises(AssertionError):search.effect(b,'new',np.array([0,1]))

    def test_veto_preserves_original(self):
        p=np.tile([.4,.6],(3,1,1));z=dict(p=p,off=np.zeros_like(p),slope=np.ones_like(p),pred=p.argmax(-1))
        b=dict(z=z,d=dict(new=np.array([[.6,-.6]])),ptr=np.array([0,1]),ix=np.array([0]),y=np.array([1]))
        a=search.effect(b,'new',np.array([0]),[0.,0.])
        self.assertFalse(a['active'][0])
        self.assertEqual(a['brier'][0],0.)

    def test_rewrite_does_not_override_abstention(self):
        q=dict(status='stop',query='')
        self.assertEqual(evolve.paraphrase('New announcement',q)['status'],'stop')
        s=dict(status='search',query='Central bank open market operations')
        self.assertEqual(evolve.paraphrase('STOP',s)['query'],s['query'])

    def test_feedback_cannot_see_unsettled_outcomes(self):
        with self.assertRaises(AssertionError):evolve.instruction(None,dict(last=0,until=0),evolve.FACT)


if __name__=='__main__':unittest.main()
