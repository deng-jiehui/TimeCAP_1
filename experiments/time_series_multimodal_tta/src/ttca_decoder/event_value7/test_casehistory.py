import unittest
from value_casehistory import (np,SEED,K,UNIT,query,retrieve,identify,empirical,MEASURED,
       unique_past,best_terms,KEYS)


class Tests(unittest.TestCase):
    def example(self,n=130):
        x=np.random.default_rng(SEED).normal(size=(n,2,5))
        t=100+np.arange(n)*10
        return dict(time=t,when=np.stack([t-1,t-2],axis=-1),x=x,due=np.stack([t+10,t+11],axis=-1),
               y=(x[:,:,:2]>0.).astype(int),ids=np.array([[str(i),str(i//2)]for i in range(n)]),
               entities=['one','two'],consequences=['up','down'])

    def test_time(self):
        z=self.example()
        a=query(z,identify(0,0))
        ix=UNIT*4
        stamp=z['time'][ix]
        h=z['due'][:,0]>=stamp
        z['y'][h]=1-z['y'][h]
        z['x'][ix+1:]=np.nan
        b=query(z,identify(0,0))
        for k in (*KEYS,'positions','support','terms'):
            np.testing.assert_equal(a[k][:ix+1],b[k][:ix+1])
        self.assertEqual(a['support'][ix],ix-1)
        self.assertTrue(np.all(z['due'][a['positions'][ix],0]<stamp))
        self.assertTrue(np.isfinite(a[MEASURED][ix]))

    def test_support(self):
        z=self.example()
        z['y'][:,0,0]=0
        a=query(z,identify(0,0,[0,1,2]))
        self.assertFalse(a['count'].any())
        self.assertFalse(np.isfinite(a[MEASURED]).any())
        self.assertEqual(len(unique_past(z,1,z['time'][50])),25)

    def test_missing(self):
        z=self.example();z['when'][70,0]=0;z['x'][71,0,2]=np.nan
        z['due'][70,0]=0
        a=query(z,identify(0,0,[2,1,0]))
        self.assertFalse(a['hit'][70]);self.assertTrue(a['hit'][71])
        self.assertEqual(a['count'][70]+a['count'][71],0)
        self.assertEqual(a['count'][72],K)
        self.assertTrue(np.all(a['positions'][72:]!=70))

    def test_ties(self):
        a=np.zeros((23,5))
        x,u=empirical(a,a[:1])
        _,g,older,d=retrieve(x,u,np.array([0,1,2]))
        np.testing.assert_equal(g[0],np.arange(22,22-K,-1))
        np.testing.assert_equal(d,np.zeros((1,K)))


if __name__=='__main__':unittest.main()
