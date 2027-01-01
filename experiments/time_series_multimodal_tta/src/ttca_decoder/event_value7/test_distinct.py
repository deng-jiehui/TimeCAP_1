import unittest
import numpy as np
from value_distinct import (DESK,CROWD,NEW,SERVICE,CONTROL,DYNAMIC,AUTO,RAW,WRITTEN,PLAIN,NO_POST,
                           plans,benefit,referenced,policy)
from value_beats import ISSUE,FIND


def memo(unassigned=False):
    n=54
    rng=np.random.default_rng(2026)
    codes=np.tile([0,0,1,2],(n,1))
    changes=np.tile([1.,1.,.1,.2],(n,1))
    if unassigned:changes[:]=0.
    updates=np.repeat(changes[:,:,None],2,axis=-1)
    keys=[dict(channel=x)for x in [DESK,DESK,DESK,CROWD]]
    hist=dict(prob=rng.dirichlet([1.,1.],n),net=np.zeros_like(changes),active=np.ones_like(codes,bool),
             hits=np.ones_like(codes,bool),delta=updates,raw=codes,brier=changes)
    cases=[]
    for item,(a,b)in enumerate(((0,1),(2,2),(3,3))):
        for key,src in [(a,ISSUE),(b,FIND)]:
            cases.append(dict(method='workshop',side=0,item=item,source=src,**{PLAIN:key}))
    h=dict(memo=hist,keys=keys,cases=cases)
    z=dict(p=rng.dirichlet([1.,1.],(3,17)))
    return h,plans(h,z)


class DistinctAnswer(unittest.TestCase):
    def test_zero_for_repeated_content(self):
        h,x=memo()
        j,d,gain,margin=referenced(h,x)
        self.assertTrue(np.array_equal(j,[0,0,0,3]))
        self.assertFalse(d[:,:2].any())
        self.assertFalse(gain[:,:2].any())
        self.assertFalse(margin.any())
        self.assertFalse(benefit(h,x)[1].any())

    def test_inconsistent_repeated_scores_rejected(self):
        h,x=memo()
        h['memo']['brier'][0,1]=2.
        with self.assertRaises(AssertionError):referenced(h,x)

    def test_same_dates_and_right_to_abstain(self):
        for stop in (False,True):
            h,x=memo(stop);sets=policy(h,x,17)
            a=sets[NEW][0]
            self.assertTrue((a==-1).all()if stop else(a>=0).all())
            for label in (SERVICE,CONTROL,NO_POST):
                np.testing.assert_array_equal(a>=0,sets[label][0]>=0)


if __name__=='__main__':unittest.main()
