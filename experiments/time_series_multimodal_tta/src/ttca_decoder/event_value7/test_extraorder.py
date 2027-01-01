import unittest
from value_extraorder import np,surplus,designate,service,T1,T2,BASE,LLM,WRITERS
from value_extraaccount import DIGITS,shared


class TestExtraOrder(unittest.TestCase):
    def test_cost_free_alternative_must_be_beaten(self):
        w=np.ones((1,24));k=np.arange(24)
        def log(g,n):
            return dict(example=k,brier=np.full((24,1),g),net=np.full((24,1),n),active=w.T>0)
        init=log(.15,.1)
        for other in (log(.2,0.),log(.15,0.),log(.1,.2)):
            self.assertEqual(surplus(init,other,w)[0].item(),0.)
        self.assertGreater(surplus(init,log(.1,0.),w)[0].item(),0.)
        self.assertEqual(surplus(log(-.1,0.),log(-.2,0.),w)[0].item(),0.)
        with self.assertRaises(AssertionError):
            surplus(init,init|dict(example=k[::-1]),w)

    def test_no_best_per_date_oracle(self):
        x=np.array([.5,-.25]*12)[:,None]
        a=dict(example=np.arange(len(x)),brier=x,net=x*0.,active=np.ones_like(x,bool))
        b=a|dict(brier=np.roll(x,1,axis=0)-.05)
        self.assertGreater(surplus(a,b,np.ones_like(x.T))[0].item(),0.)

    def test_nondivisible_and_discussion(self):
        h=dict(keys=[dict(channel=DIGITS),dict(channel='discussion')])
        a=np.array([0,0,1,1,-1])
        bids=dict(a=a,b=a)
        spend=dict(a=np.array([10,10,10,0,0]),b=np.array([5,10,5,10,0]))
        d=shared(h,bids,spend,['a','b'])
        self.assertEqual(d.tolist(),[0,10,5,0,0])
        self.assertEqual(spend['a'][0],10)
        with self.assertRaises(AssertionError):
            shared(h,bids|dict(a=a[::-1]),spend,['a','b'])

    def test_decisions_before_evidence(self):
        n=3
        h=dict(keys=[dict(channel='published')]*3,tags=[(0,0,'published')],
            grid={T1:np.array([[0,-1,1]]),T2:np.array([[1,-1,2]])})
        q=np.array([[.0,.1,.1],[.2,.0,.3],[.0,.0,.0]])
        z=dict(ix=np.arange(n));m=dict(p=np.full((n,2),.5),conditional=q,raw=q)
        reach=np.ones_like(q,bool)
        a,b=designate(h,z,m,reach,(T1,T2),LLM)
        np.testing.assert_array_equal(a,[1,2,-1])
        np.testing.assert_array_equal(b,[0,1,-1])
        reach[1,2]=False
        c,e=designate(h,z,m,reach,(T1,T2),LLM)
        np.testing.assert_array_equal(c,[1,0,-1])
        required=np.array([0,-1,0])
        a,b=designate(h,z,m,reach,(T1,T2),LLM,required)
        np.testing.assert_array_equal(a,[1,-1,0])
        np.testing.assert_array_equal(service(h,a),service(h,required))
