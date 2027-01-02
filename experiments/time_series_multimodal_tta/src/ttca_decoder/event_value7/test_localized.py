import unittest
from value_localized import (units,learn,np,SEED,UNIFORM,TWO,MIN,partition,timeline,STAGES)


class TestLocal(unittest.TestCase):
    def test_shared(self):
        a=dict(x=np.array([[[6.],[2.],[4.]],[[6.],[2.],[4.]],[[6.],[2.],[4.]]]),
              span=np.array([[[1],[1],[1]],[[1],[1],[2]],[[1],[1],[2]]]),
              when=np.array([[3,3,3],[4,4,5],[6,7,6]]))
        x,n=units(a,np.arange(3),dict(members=[0,1,2],metric=0,unit=0))
        np.testing.assert_equal(n,[3,2,1])
        np.testing.assert_allclose(x[:2],[[4,6,3],[4,6,4]])
        self.assertTrue(np.isnan(x[2,2]))
        np.testing.assert_equal(x[2,:2],[6.,6.])

    def test_unpaired(self):
        n=max(100,2*MIN)
        r=np.random.default_rng(SEED)
        p=r.dirichlet([1.,1.],n)
        x=r.normal(size=(n+12,3,3));ok=np.ones_like(x,bool)
        x[-12:,:,2]=0.;ok[-12:,:,2]=False
        y=r.integers(0,2,n)
        v,_=learn(p,y,x,ok,UNIFORM);w,_=learn(p,y,x,ok,TWO)
        np.testing.assert_equal(v,w)

    def test_temporal_gap(self):
        n=251
        z=dict(times=np.arange(n),ids=np.arange(n),end=np.arange(n)+3,phase=(np.arange(n)>=151).astype(int))
        x=partition(z)
        for a,b in zip(x,x[1:]):self.assertLess(max(z['end'][a]),min(z['times'][b]))
        list_=list(timeline(z))
        for s,h,j in list_:
            self.assertLess(z['end'][h].max(),z['times'][j].min())
        np.testing.assert_equal(np.concatenate([j for s,h,j in list_]),np.concatenate(x[1:]))


if __name__=='__main__':unittest.main()
