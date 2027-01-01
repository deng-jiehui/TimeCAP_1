import unittest
import numpy as np
import value_foilworth as p
import value_foilread as r
import value_foilpolicy as decisions


class Attribution(unittest.TestCase):
    def test_vectorized_action_ledger(self):
        rng=np.random.default_rng(p.SEED)
        n=260
        for k in (2,3):
            q=rng.random((3,n,k));q/=q.sum(-1,keepdims=True)
            z=dict(p=q,off=np.zeros_like(q),slope=np.ones_like(q),pred=q.argmax(-1))
            y=rng.integers(k,size=n)
            delta=rng.normal(size=(n,10)).clip(-1.9,1.9)
            focus=rng.integers(k,size=10)
            result=p.credit(z,np.ones(n,bool),y,delta,focus)
            old=p.stats(y,z['pred'],q)
            for j,d in enumerate(result):
                v=np.zeros((n,k));v[:,focus[j]]=delta[:,j]*p.reach(z)
                new=p.moved(q,v)
                f=p.stats(y,new.argmax(-1),new)
                np.testing.assert_allclose(d['seeds'],f[:,0]-old[:,0],atol=1.e-12)
                g=(p.brier(q,y)-p.brier(new,y)).mean(0).sum()
                self.assertAlmostEqual(g,d['gain'])
                self.assertAlmostEqual(g,sum(m['g']for m in d['sides']))

    def test_training_only(self):
        rng=np.random.default_rng(p.SEED)
        c=200;n=22
        def make(n):
            prob=np.tile([[[.55,.45]]],(3,n,1))
            return dict(p=prob,times=np.arange(n),start=np.arange(n),end=np.arange(n)+1)
        a=make(c)
        h=dict(y=rng.integers(2,size=c),p=a['p'].mean(0),context=r.controls(a))
        x=rng.normal(size=(c,1,2))
        x[:,0,0]+=h['y']*2.
        u=rng.normal(size=(n,1,2))
        valid=np.ones((n+c,1,2),bool)
        valid[-2]=False
        def run(m):
            return r.corrections(h,make(m),x,u[:m],np.array([1]),valid[:m+c])
        full=run(n);short=run(5)
        self.assertGreater(full[1][0,0],0.)
        np.testing.assert_allclose(full[0][:5],short[0],atol=1.e-10)
        np.testing.assert_array_equal(full[1],short[1])
        self.assertFalse(full[0][-2].any())

    def test_retain(self):
        a=np.tile([[[.5,.5]]],(3,24,1))
        z=dict(p=a,pred=a.argmax(-1),off=np.zeros_like(a),slope=np.ones_like(a),ix=np.arange(24))
        d=dict(layout=[dict(valid=True)],focus=np.array([1]),correction=np.full((1,24,1,3),1.),
               index=np.zeros((24,1,3),int))
        plan=dict(j=0,price=0.,find='center',read='contrast',v=dict(body=np.array([False,False])))
        item=decisions.apply(z,d,plan)
        np.testing.assert_array_equal(item['p'],a)
        self.assertTrue((item['request']==-1).all())
        item=decisions.apply(z,d,plan,scene='mandatory')
        np.testing.assert_array_equal(item['p'],a)
        self.assertTrue(item['observed'].all())
        item=decisions.apply(z,d,plan,scene='both')
        self.assertTrue((item['pred']==1).all())


if __name__=='__main__':unittest.main()
