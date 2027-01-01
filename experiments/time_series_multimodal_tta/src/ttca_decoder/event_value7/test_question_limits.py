"""Behavioral invariants for counterfactual questions and safe omissions."""
import unittest
import numpy as np
from value_actionloss import infer,partitions,evaluate
from value_backcast import moved
from value_panel import posterior
from value_reachability import band,possible
from value_purchases import paired,plans,schedule,value
from value_paidgate import mask


def situation(n,k):
    rng=np.random.default_rng(2026)
    p=rng.dirichlet(np.ones(k),size=(3,n))
    z=dict(p=p,off=rng.normal(scale=.02,size=p.shape),slope=rng.uniform(.4,1.6,size=p.shape))
    z['pred']=posterior(z,p)
    return z


def training(k):
    rng=np.random.default_rng(2022)
    y=rng.integers(0,k,112);r=rng.normal(size=(112,5))
    r[:,0]+=y
    r[:,1]=np.nan
    r[:,-1]=3.
    return dict(pre=rng.dirichlet(np.ones(k),size=112),truth=y,readings=r)


class Limits(unittest.TestCase):
    def test_record_cut(self):
        t=np.arange(128)*3600
        z=dict(times=t,end=t+2*3600)
        got=list(partitions(z,np.arange(125)))
        self.assertGreater(len(got),1)
        dates=[]
        for old,new in got:
            self.assertLess(z['end'][old].max(),z['times'][new].min())
            dates.extend(new)
        np.testing.assert_equal(dates,np.arange(50,125))

    def test_null_is_zero(self):
        z=situation(11,3)
        cost,valid=evaluate(z,np.arange(11),np.zeros((11,2,3)),np.zeros(11,int))
        self.assertFalse(cost.any() or valid.any())
        bought,_=value(cost,valid,np.ones_like(cost,bool),np.ones((3,11)))
        self.assertFalse(bought.any())

    def test_matching_rejects_unnamed_sibling(self):
        x=[dict(item=1,source='subject',body=3,method='cold',side=0),
           dict(item=2,source='subject',body=2,method='cold',side=0),
           dict(item=2,source='language',body=4,method='cold',side=0)]
        np.testing.assert_equal(paired(x),[[2,4,0,2]])

    def test_mask_is_only_removal(self):
        a=np.array([1,2,-1,4])
        new=mask((a,a,a),np.array([False,True,True,False]))
        np.testing.assert_array_equal(new[0],[-1,2,-1,-1])

    def test_interval_check(self):
        rng=np.random.default_rng(2024)
        for k in (2,3,6):
            h=training(k);z=situation(29,k)
            # Give the property test one analytically stable case and one uncertain case.
            z['p'][:,0,:]=.001/(k-1)
            z['p'][:,0,0]=.999
            z['p'][:,1,:]=1./k
            z['off'][:,:2,:]=0.
            z['slope'][:,:2,:]=1.
            z['pred']=posterior(z,z['p'])
            p=z['p'].mean(0)
            lo,hi=band(h,p)
            can=possible(z,lo,hi)
            self.assertFalse(can[2:,1].any()or can[2:,-1].any())
            self.assertFalse(can[0].any())
            self.assertTrue(can[1].all())
            for a in range(28):
                x=rng.normal(size=(len(p),5))*4
                x[a,0]=np.nan
                d,ok=infer(h['pre'],h['truth'],h['readings'],p,x)
                self.assertFalse(d[~ok].any())
                self.assertFalse(d[a,0].any())
                base=z['p'][:,:,None,:]
                pred=(z['off'][:,:,None,:]+z['slope'][:,:,None,:]*moved(base,d[None])).argmax(-1)
                flip=(pred!=z['pred'][:,:,None]).any(0)
                self.assertFalse(np.any(flip&~can))

    def test_tied_boundary_not_omitted(self):
        z=dict(off=np.zeros((3,1,2)),slope=np.ones((3,1,2)),p=np.full((3,1,2),.5),pred=np.zeros((3,1),int))
        x=np.zeros((1,1,2))
        self.assertTrue(possible(z,x,x)[0,0])


if __name__=='__main__':unittest.main()
