import unittest
from value_transferguard import (np,rates,evidence,accept_vote,historic,restrict,
    JOINT,NEUTRAL,REPAIR,DEFEND,SEEDS)


class TestVoteTransfer(unittest.TestCase):
    def test_protect_both_sides(self):
        y=np.array([1,1,0,0,2])
        w=np.ones(5);signal=y!=0
        r=rates(w,np.ones(5,bool),signal,y,0,1)
        np.testing.assert_allclose(r,[5/6,1/6,.5])
        a=np.array([.61,.35,.04]),np.zeros(3),np.ones(3),0,1
        self.assertTrue(accept_vote(r,JOINT,*a))
        self.assertFalse(accept_vote((r[1],r[0],r[2]),JOINT,*a))
        self.assertTrue(accept_vote(r,NEUTRAL,*a))
        self.assertFalse(accept_vote(r,REPAIR,*a))
        self.assertTrue(accept_vote(r,DEFEND,*a))

    def test_known_prior_utility(self):
        p=np.array([.32,.58,.10]);off=np.array([.41,0.,0.])
        self.assertFalse(accept_vote((.52,.48,.5),JOINT,p,off,np.ones(3),0,1))
        self.assertTrue(accept_vote((1.,0.,.5),JOINT,p,off,np.ones(3),0,1))

    def test_missing_class(self):
        v=np.ones(3,bool)
        r=rates(v.astype(float),v,v,v.astype(int),0,1)
        self.assertFalse(accept_vote(r,JOINT,np.array([.5,.5]),np.zeros(2),np.ones(2),0,1))

    def test_match_seed_and_direction(self):
        h=dict(prior=np.array([[0,1,0],[1,1,1]]),issued=np.array([[[0],[1],[1]],[[0],[0],[0]]]),
            gap=np.array([[[[0,.1]],[[0,1]],[[0,.4]]],[[[0,.1]],[[0,1]],[[0,.4]]]]))
        before,soft=evidence(h,0,0,0,1,False)
        _,hard=evidence(h,0,0,0,1,True)
        self.assertEqual(before.tolist(),[True,False,True])
        self.assertEqual(soft.tolist(),before.tolist())
        self.assertEqual(hard.tolist(),[False,False,True])
        self.assertFalse(evidence(h,1,0,0,1,False)[1].any())

    def test_future_and_net(self):
        p=np.array([[[.6,.4],[.6,.4]]])
        z=dict(p=p,off=np.zeros_like(p),slope=np.ones_like(p),pred=p.argmax(-1),
                 times=np.array([3,6]),end=np.array([5,8]))
        h=dict(example=np.array([1]),episodes=np.arange(2),settled=np.array([8]),clock=np.array([6]),
            through=np.array([5]),truth=np.array([0,1]),delta=np.array([[[0.,1.]]]),net=np.array([[1.]]),
            active=np.ones((1,1),bool),prob=p[0,[1]])
        self.assertEqual(historic(z,h,9)['issued'].item(),1)
        for a,k in [(h,8),(h|dict(through=np.array([6])),9),(h|dict(net=np.array([[-1.]])),9)]:
            with self.assertRaises(AssertionError):historic(z,a,k)

    def test_exact_fallback_preserves_receipt(self):
        p=np.array([[[.5,.5]],[[.4,.6]]])
        z=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p))
        new=np.array([[[.1,.9]],[[.8,.2]]]);yes=np.ones((2,1),bool)
        a=dict(p=new,pred=new.argmax(-1),observed=yes,asked=yes,step=np.full((2,1),.4),
            request=np.zeros((2,1),int))
        result=restrict(z,a,np.array([[True],[False]]))
        np.testing.assert_array_equal(result['p'][0],new[0])
        np.testing.assert_array_equal(result['p'][1],p[1])
        np.testing.assert_array_equal(result['observed'],yes)
        np.testing.assert_array_equal(result['request'],a['request'])
