"""Admissibility and effective observation counts are independent of forecast labels."""
import unittest
from value_releaseunit import (np,share,ROTATION,grade,commitments,
                               certify,reachable,MAXIMUM,moved,posterior,utility,value)


class Independent(unittest.TestCase):
    def test_agreement(self):
        p=np.asarray([.8,.1,.1]);q=np.array([p[list(perm)]for perm in ROTATION])
        g,v,m=grade(q)
        self.assertEqual((g,m),(0,3))
        np.testing.assert_allclose(v,p)
        self.assertEqual(grade(np.tile(p,(3,1)))[0],-1)
        self.assertEqual(grade(np.ones((3,3))/3.)[0],-1)

    def test_weight(self):
        a=np.array(['a','a','b','a',''])
        on=np.array([[1,0],[1,1],[1,1],[0,1],[0,0]],bool)
        weight=share(a,on)
        np.testing.assert_allclose(weight.sum(0),[2.,2.])
        np.testing.assert_allclose(weight[:,1],[0.,.5,1.,.5,0.])
        on[4,0]=True
        with self.assertRaises(ValueError):share(a,on)

    def test_singletons(self):
        r=np.random.default_rng(45)
        ok=r.random((32,5))>.15;g=r.normal(size=ok.shape)*ok;f=np.sign(g)
        w=r.random((8,32))
        a,_=value(g,f,ok,w);b,_=utility(g,f,ok.astype(float),w)
        np.testing.assert_allclose(a,b)

    def test_single_coordinate(self):
        rng=np.random.default_rng(9);n=81
        for k in (2,3):
            p=rng.dirichlet(np.ones(k),size=(3,n))
            z=dict(p=p,slope=rng.uniform(.1,1.,size=p.shape),off=rng.uniform(-.3,.3,size=p.shape))
            z['pred']=posterior(z,p)
            jj=np.arange(n)%k
            possible=np.stack([np.stack([reachable(z,c,s)for s in (-1.,1.)],1)for c in range(k)],1)
            approvals=rng.random((n,k,2))<.7
            q=certify(jj,dict(approved=approvals,possible=possible,k=k))
            for x in np.linspace(-MAXIMUM,MAXIMUM,31):
                d=np.zeros((n,k))
                d[np.arange(n),jj]=x*approvals[np.arange(n),jj,int(x>0)]
                r=posterior(z,moved(p,d))
                np.testing.assert_array_equal(r[:,q<0],z['pred'][:,q<0])
