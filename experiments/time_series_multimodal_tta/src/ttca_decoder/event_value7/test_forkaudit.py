import unittest
from value_forkaudit import split,tally,contribution,np
from value_spanpolicy import shrink,posterior,softmax,MAXIMUM,terms_of_trade
from value_spanprice import importance


class DifferenceAudit(unittest.TestCase):
    def test_disagreement(self):
        y=np.array([1,1,1,0,0])
        a=np.array([1,1,0,1,1])
        b=np.array([0,0,1,0,2])
        s=np.array([1,0,1,1,0])
        m=tally(a,b,s,y)
        for k in ['avoided_damage','got_back','created_damage','missed_repair','different_both_wrong']:
            self.assertEqual(m[k],1)
        self.assertEqual(m['win'],2);self.assertEqual(m['loss'],2)
        f=split(a,b,s)
        np.testing.assert_array_equal(f[2],[0,1,0,0,1])
        u=np.random.default_rng(6).normal(size=(150,5))
        x=contribution(u)
        np.testing.assert_allclose(x[:,:2].sum(1),x[:,2])
        np.testing.assert_allclose(x[:,3]-x[:,4],x[:,2])

    def test_issuance(self):
        x=np.array([[-1,2],[1,2],[1,2],[1,3]])
        w=importance(x)
        np.testing.assert_allclose(w.sum(0),[1,2])
        self.assertEqual(w[0,0],0.)

    def test_compress(self):
        rng=np.random.default_rng(12)
        for k in [2,3]:
            m=93
            p=rng.dirichlet(np.ones(k),size=(3,m))
            z=dict(p=p,slope=rng.random(size=p.shape),off=rng.uniform(-.25,.25,size=p.shape))
            z['pred']=posterior(z,p)
            book=[dict(target=c,sign=s)for c in range(k)for s in (-1,1)]
            a=rng.integers(-1,len(book),m)
            b=shrink(z,a,book)
            for d in np.linspace(0.,MAXIMUM,20):
                u=np.zeros((m,k))
                u[np.arange(m),a//2]=d*np.where(a<0,0,(a%2)*2-1)
                out=posterior(z,softmax(np.log(p)+u,axis=-1))
                np.testing.assert_array_equal(out[:,b<0],z['pred'][:,b<0])
