"""Maturity, embargo, coverage and probability audits for the auxiliary forecaster."""
import unittest
from unittest.mock import patch
import numpy as np
import value_witnessmodel as m
import value_witnessskill as s


def make_data():
    n=4*m.UNIT;w=3
    time=1000+np.arange(n)*10
    when=time[:,None]-np.arange(w)-2
    due=np.repeat(time[:,None]+10,w,axis=1)
    ids=np.arange(n*w).reshape(n,w).astype(str)
    ids[1]=ids[0]
    x=np.random.default_rng(2022).normal(size=(n,w,2))
    y=np.stack([x[:,:,0]>0.,x[:,:,1]<0.],axis=-1).astype(np.int8)
    x[21,2]=np.nan
    return dict(time=time,when=when,due=due,x=x,y=y,ids=ids,
                entities=np.arange(w),consequences=['event','other'])


class Horizon(unittest.TestCase):
    def test_history(self):
        z=make_data()
        q=m.history(z,z['time'][7])
        self.assertEqual(len(q),5*3)
        self.assertFalse(np.isin(q[:,0],[1,6,7]).any())
        self.assertTrue((q[:,0]<6).all())

    def test_scramble(self):
        y=np.arange(30).reshape(15,2)
        entity=np.arange(len(y))%3
        a=m.shifts(y,entity)
        self.assertTrue(np.all(a!=y))
        for j in range(3):
            np.testing.assert_equal(np.sort(a[entity==j],0),np.sort(y[entity==j],0))

    def test_held(self):
        z=make_data()
        b,h=m.produce(z)
        at=h[0]['start']
        self.assertTrue(0<at<len(z['time']))
        self.assertTrue((b['through']<z['time']).all())
        self.assertTrue(np.isfinite(b[m.TRAINED][at]).all())
        change=(z['due']>=z['time'][at])
        z['y'][change]=1-z['y'][change]
        z['x'][at+1:]+=1.e3
        c,_=m.produce(z)
        for method in m.AXES:
            np.testing.assert_array_equal(b[method][:at+1],c[method][:at+1])
        self.assertFalse(np.array_equal(c[m.TRAINED][-1],b[m.TRAINED][-1]))
        assert s.auxiliary(z,c,'d',0)[0]['rows']>0

    def test_nominal_cutoff(self):
        z=make_data()
        selected=np.array([1,8,11])
        t=z['time'].copy()
        t[8]+=1
        with patch.object(m,'calendar',return_value='c'),patch.object(m,'catalog',return_value=z), \
            patch.object(m,'data',return_value=dict(times=t)),patch.object(m,'address',return_value=selected) as old:
            np.testing.assert_equal(m.aligned('weather',selected),[1,-1,11])
            np.testing.assert_equal(m.aligned('weather',selected,rule=m.DECLARED),selected)
            old.assert_called_once()

    def test_sampling(self):
        z=make_data();x=z['x'][:4,0]
        _,q,w=m.features(x,x,3,[0,1,2,2],[1,2,0,1],np.array([0,0,0,1]))
        self.assertEqual(q.shape[1],10)
        np.testing.assert_allclose(np.bincount([0,0,0,1],w),[1.,1.])
        np.testing.assert_equal(s.pool(np.array([[[0.,np.nan],[.4,np.nan]]])),[[.2,np.nan]])


if __name__=='__main__':unittest.main()
