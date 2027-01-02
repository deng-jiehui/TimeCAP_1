import unittest
from unittest.mock import patch
import numpy as np
import value_directreport as r
import value_recordpanel as p
import value_crossforecast as f


def sample(n=85):
    days=np.arange(100,100+n)*100
    x=np.sin(np.arange(n))
    z=dict(y=(x[:,None,None]>0).astype(int),due=days[:,None]+135,time=days,
         witness=days[:,None].astype(str),when=days[:,None]-1,ids=days[:,None].astype(str))
    return z,[np.column_stack([x,x*2])]


class Receipts(unittest.TestCase):
    def test_distinct(self):
        np.testing.assert_equal(f.once(np.array([['one','','a'],['one','1','b'],['two','2','a']])),
                                [[1,0,1],[0,1,1],[1,1,0]])

    def test_change_future(self):
        z,v=sample()
        d,_=f.produce(z,v)
        z['y'][z['due']>=z['time'][48]]=1-z['y'][z['due']>=z['time'][48]]
        v[0][49:]+=100.
        e,_=f.produce(z,v)
        for a in f.AXES:np.testing.assert_equal(d[a][:49],e[a][:49])
        self.assertTrue(np.isfinite(e[f.TRAINED][48]).all())
        self.assertTrue((e['through']<z['time']).all())

    def test_cannot_validate(self):
        z,v=sample()
        z['y'][:]=0
        d,_=f.produce(z,v)
        for name in f.AXES:self.assertFalse(np.isfinite(d[name]).any())

    def test_duplicate_sources_and_missing(self):
        z,v=sample()
        z['ids'][50]=z['ids'][2]
        z['when'][51]=0;z['ids'][51]=''
        d,_=f.produce(z,v)
        self.assertFalse(np.isfinite(d[f.TRAINED][50:52]).any())
        self.assertTrue(np.isfinite(d[f.TRAINED][52]).all())

    def test_historical_label_only(self):
        z,v=sample()
        z['due'][:,0]=z['time'][-1]+1
        d,_=f.produce(z,v)
        self.assertFalse(np.isfinite(d[f.TRAINED]).any())

    def test_linear_signal(self):
        x=np.tile([[-1.],[1.]],(40,1));y=(x[:,None,:]>0).astype(int)
        q=f.estimate(x,y,np.ones((80,1),bool),np.array([[.5],[-.5]]))
        self.assertGreater(q[f.TRAINED][0,0,0],.5)
        self.assertLess(q[f.TRAINED][1,0,0],.5)

    def test_observation_time(self):
        h=r.H
        u=dict(time=np.array([5*h,6*h,7*h]),entities=['KAAA'])
        b=dict(clock=u['time'][::2],stamp=np.array([[4*h],[6*h]]),
              row=np.array([[2],[7]]),x=np.ones((2,1,len(r.FIELDS))))
        with patch.object(r,'observation',lambda k:b):
            g=r.transcript(u,0)
            np.testing.assert_equal(g['when'][:,0],[4*h+r.WAIT,0,6*h+r.WAIT])
            b['stamp'][0,0]=5*h-r.WAIT
            with self.assertRaises(AssertionError):r.transcript(u,0)

    def test_same_cost(self):
        z,v=sample()
        z.update(streams=['first','second'],entities=['A'],events=['E'])
        for k in z['streams']:
            z[k+'_ids']=z['ids'];z[k+'_x']=v[0][:,None,:];z[k+'_when']=z['when']
            z[k+'_keys']=[k+'A'];z[k+'_bill']=np.ones_like(z['when'])
        p.validate(z,z['time'][-1]+500)
        z['second_bill'][0]+=1
        with self.assertRaises(AssertionError):p.validate(z,z['time'][-1]+500)


if __name__=='__main__':unittest.main()
