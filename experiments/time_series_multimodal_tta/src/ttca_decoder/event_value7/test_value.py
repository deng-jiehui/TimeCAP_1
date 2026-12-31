"""CPU mechanism tests, no access to held predictions or outcomes."""
from value_data import np,SEED,TASKS
from value_moments import moments,gain,policy,pre_action,BEFORE,fraction
from value_check import brier
from value_memory import lookup,revised
from value_contrast import condition,logcontrast
from value_archive import admit
from value_web import public_words
import unittest


class TestControls(unittest.TestCase):
    def setUp(self):
        q=np.random.default_rng(SEED)
        n,k,a=31,3,4
        self.y=q.integers(k,size=n)
        p=q.dirichlet(np.ones(k),(3,n))
        m=q.dirichlet(np.ones(k+1),(n,a))
        self.z=dict(p=p,off=np.zeros_like(p),slope=np.ones_like(p),pred=p.argmax(-1),
                    body=m,title=m.copy(),doc=np.full((n,a),'yes'),wording=np.full((n,a),'query'),
                    queries=q.normal(size=(n,a,1024)),times=np.arange(n),start=np.arange(n),end=np.arange(n)+1)
        self.v=np.ones((3,n,a))
        self.a=.25*self.v

    def test_abstain(self):
        z=self.z
        for v,w in ((-self.v,self.a),(self.v,np.zeros_like(self.a))):
            ret=policy(z,v,w,[0,2,3])
            self.assertTrue(np.array_equal(ret['p'],z['p']))
            self.assertTrue(np.array_equal(ret['pred'],z['pred']))
            self.assertEqual((ret['request']>=0).all(),bool(v.min()>0))
        z['doc'][:]=''
        self.assertTrue(np.array_equal(policy(z,self.v,self.a,[2])['p'],z['p']))

    def test_marginal(self):
        z=self.z
        r=moments(z['p'],self.y,z['body'])
        for j in range(4):
            moved=policy(z,self.v,self.a,[j])
            actual=(brier(z['p'],self.y)-brier(moved['p'],self.y)).mean(0)
            np.testing.assert_allclose(actual,gain(r,.25)[:,j],atol=1.e-13)
        self.assertTrue(np.all(fraction(r)[r[:,:,0]<0]==0))

    def test_no_peek(self):
        z=self.z
        x=pre_action({k:z[k]for k in BEFORE})
        z['body'][:]=0
        z['doc'][:]=''
        self.assertTrue(np.array_equal(x,pre_action({k:z[k]for k in BEFORE})))
        with self.assertRaises(AssertionError):pre_action(z)


    def test_irrelevant(self):
        for body,title in [([.05,.15,.8],[.1,.3,.6]),([0.,0.,1.],[.2,.1,.7])]:
            delta=logcontrast(np.asarray(body),np.asarray(title))
            self.assertTrue(np.array_equal(delta,np.zeros(2)))
        p=np.array([0.,.4,.6])
        self.assertTrue(np.array_equal(condition(p,np.zeros_like(p)),p))
        changed=condition(p,np.array([.0,.3,-.1]))
        self.assertEqual(changed[0],0.)
        self.assertGreater(changed[1],p[1])
        self.assertEqual(changed.argmax(),p.argmax())

    def test_private_history(self):
        z=self.z
        z['title']=z['title'][:,:,::-1]
        z['times']=z['times']//2
        queries=np.full_like(z['pred'],2)
        queries[:,6]=-1
        r=lookup(z,queries)
        z['body'][:,0]=0.
        z['body'][6]=0.
        altered=lookup(z,queries)
        for a,b in zip(r,altered):np.testing.assert_array_equal(a,b)
        z['body'][8,2]=0.
        later=lookup(z,queries)
        np.testing.assert_array_equal(r[1][:,:10],later[1][:,:10])
        self.assertFalse(np.array_equal(r[1][:,10:],later[1][:,10:]))
        p,y=revised(z,later,.125)
        np.testing.assert_array_equal(p[:,6],z['p'][:,6])
        np.testing.assert_array_equal(y[:,6],z['pred'][:,6])

    def test_asof(self):
        t=TASKS[0]
        view=dict(cut=100,start=101,end=150,task=t)
        d=dict(stream='zone',ts=90,region='NWS/OKX',spans=[dict(start=140,end=160)])
        self.assertTrue(admit(view,d))
        for changes in [dict(region='NWS/MTR'),dict(ts=100),dict(next=91),dict(expires=100),
                        dict(spans=[dict(start=150,end=175)]),dict(spans=[dict(start=1,end=101)])]:
            self.assertFalse(admit(view,{**d,**changes}))

    def test_web(self):
        self.assertTrue(public_words('public bulletin weather alerts'))
        for text in ('https://site.invalid/here','user@example.org traffic news','access password numbers',
                    'private id 901831231432','raw history & key = 100'):
            self.assertFalse(public_words(text))


if __name__=='__main__':unittest.main()
