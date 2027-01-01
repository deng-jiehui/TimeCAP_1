import unittest
import numpy as np
from value_factpolicy import (filter_return,SUPERVISED,VOID,SHIFT,STAT,BROAD,OBSERVE,LITERAL,DESK,
    plan,ACTOR,AUTO,SAME,DIRECT,REFINE,PERMUTED,BASIC,CONDITIONED,NO_REJECT,TIME,FORCE)
from value_factbasis import difference


class Audit(unittest.TestCase):
    def test_relabeling_does_not_create_credit(self):
        n=25;k=2
        def drive(m,sign):
            source=dict(cut=np.arange(n),ix=np.arange(n),
                active=np.ones((n,m),bool),delta=np.tile([[[.1,-.1]]],(n,m,1)),
                brier=np.full((n,m),sign*.1),net=np.zeros((n,m)))
            index=dict(questions=[dict(service=DESK)]*m,code=np.full((n,m),'identical'))
            return filter_return(source,np.ones((2,n)),DESK,
                    np.array([[.3,-.3],[-.1,.1]]),np.array([0,1]),index)
        np.testing.assert_array_equal(drive(1,1),[True,False])
        np.testing.assert_array_equal(drive(4,1),drive(1,1))
        np.testing.assert_array_equal(drive(3,-1),[False,False])

    def test_projection_has_no_direction_for_duplicate(self):
        a=np.array([.2,.1]);b=np.array([-.2,.1])
        self.assertIsNone(difference(a,a))
        x=difference(a,b)
        np.testing.assert_allclose(x,-difference(b,a))
        self.assertAlmostEqual(np.linalg.norm(x),1.)

    def test_refusal_and_pairing(self):
        fields=[dict(idx=0,service=DESK,method=m,source=p,aim=1,status='search')
                for m in (SUPERVISED,VOID,SHIFT,STAT,BROAD)for p in (OBSERVE,LITERAL)]
        gain=np.ones((3,len(fields)));gain[1]=0;gain[2,1]=3.
        example=dict(questions=fields,earned=gain,p=np.array([[.4,.6]]*3),
                regular=gain,raw=gain,local=gain)
        acted=plan(example)
        np.testing.assert_array_equal(acted[ACTOR],[0,-1,1])
        np.testing.assert_array_equal(acted[DIRECT],[0,-1,0])
        np.testing.assert_array_equal(acted[REFINE],[1,-1,1])
        self.assertTrue(np.all(acted[FORCE]>=0))
        for key in [DIRECT,REFINE,SAME,BASIC,PERMUTED,NO_REJECT,TIME]:
            np.testing.assert_array_equal(acted[ACTOR]>=0,acted[key]>=0)


if __name__=='__main__':unittest.main()
