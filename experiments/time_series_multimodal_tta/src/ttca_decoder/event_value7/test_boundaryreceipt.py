import unittest
from value_boundaryreceipt import (np,SEED,without,diagnostic,f_deltas,inside)


def score(y,p,k):
    return np.mean([2*((p==j)&(y==j)).sum()/max(1,(p==j).sum()+(y==j).sum())for j in range(k)])


class Check(unittest.TestCase):
    def test_full(self):
        rng=np.random.default_rng(SEED)
        for n,k,span in [(5,2,8),(16,3,8),(33,4,13),(1,3,1)]:
            y=rng.integers(k-1,size=n);old=rng.integers(k,size=n);q=rng.integers(k,size=(n,7))
            def brute(d):return [score(y,v,k)-score(y,old,k)for v in d.T]
            cases=[brute(q)]
            for j in range(max(1,n-span+1)):
                p=q.copy();p[j:j+span]=old[j:j+span,None];cases.append(brute(p))
            np.testing.assert_allclose(f_deltas(y,old,q,k,span),cases,atol=1e-14)

    def test_spill(self):
        n=20
        old=np.zeros((3,n),int);new=np.ones((3,n,4),int)
        y=np.ones(n,int)
        new[:,4:,0]=0;new[:,:,1]=2;new[0,:,3]=2
        z=dict(y=y,p=np.ones((*old.shape,3))/3,pred=old)
        g=diagnostic(z,new,[dict(a=0,b=1)]*4,np.ones((n,4)),8)
        np.testing.assert_array_equal(g['matched'],[4,0,20,0])
        np.testing.assert_array_equal(g['stable'],[False,False,True,False])
        np.testing.assert_array_equal(g['earlier'],[True,False,True,False])
        np.testing.assert_array_equal(g['other'],[0,20,0,20])
        np.testing.assert_array_equal(g['fix'],[4,0,20,20])
        np.testing.assert_array_equal(g['pair_fixes'],[4,0,20,0])

    def test_insufficient(self):
        y=np.array([1,0]*12);p=np.zeros((3,len(y)),int)
        q=np.broadcast_to(y[None,:,None],(3,len(y),1))
        z=dict(y=y,p=np.ones((*p.shape,2))*.5,pred=p)
        g=diagnostic(z,q,[dict(a=0,b=1)],(1.-2.*y)[:,None],8)
        self.assertGreater(g['f_robust'][0],0.)
        self.assertFalse(g['earlier'][0])
        self.assertFalse(g['stable'][0])


if __name__=='__main__':unittest.main()
