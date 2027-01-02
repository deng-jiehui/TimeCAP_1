import unittest
from value_relationcheck import (np,design,fisher,separate,SINGLE,ADD,CROSS,PRODUCT,MAXIMUM,MIN,SEED,steps)
from value_replyloss import response


class TestRelations(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(SEED)
        self.m=max(80,2*MIN)
        self.x=rng.normal(size=(self.m+14,4))
        self.ok=rng.random(self.x.shape)>.1
        self.x[~self.ok]=0.
        self.y=rng.integers(0,3,size=self.m)
        self.p=rng.dirichlet([3.,5.,4.],size=self.m)

    def test_fisher(self):
        a=np.array([[0,2],[0,1],[2,3]])
        for mode in (SINGLE,ADD,CROSS,PRODUCT):
            X,ok=design(self.x,self.ok,a if mode!=SINGLE else a[:,1:2],mode)
            d,c=fisher(self.p,self.y,X,ok)
            for i in range(len(a)):
                v=response(self.p,X[:self.m,i],X[self.m:,i],self.y)
                np.testing.assert_allclose(v,d[:,i],atol=1.e-10)
            self.assertTrue((abs(d)<=MAXIMUM+1.e-9).all())
            self.assertFalse(d[~ok[self.m:]].any())

    def test_swap(self):
        u=np.array([[1,2],[2,1]])
        d,c=fisher(self.p,self.y,*design(self.x,self.ok,u,CROSS))
        np.testing.assert_allclose(d[:,0],d[:,1],atol=1.e-10)

    def test_refuse_one_missing(self):
        self.x[-1,2]=0.
        self.ok[-1,2]=False
        for mode in (ADD,CROSS,PRODUCT):
            X,ok=design(self.x,self.ok,np.array([[0,2]]),mode)
            self.assertFalse(ok[-1,0])
            self.assertFalse(X[-1,0].any())

    def test_disjoint(self):
        fields=[dict(sources=q)for q in [('a','b'),('b',),('z',)]]
        self.assertEqual(separate(fields).tolist(),[[0,2],[1,2]])
        self.assertEqual(separate(fields[:2]).shape,(0,2))

    def test_timeline(self):
        z=dict(phase=np.array([0]*60+[1]*30),times=np.arange(90),end=np.arange(90)+2)
        (a,b),(h,c)=steps(z)
        self.assertLess(z['end'][a].max(),z['times'][b].min())
        self.assertLess(z['end'][h].max(),z['times'][c].min())


if __name__=='__main__':unittest.main()
