import unittest
import numpy as np
from value_analogs import donors,reference,estimate
from value_analogcheck import change,OPERATIONS
from value_interview import issue


class AnalogTest(unittest.TestCase):
    def test_only_history(self):
        ids=donors(np.arange(6.)[:,None],np.array([[2.],[5.]]),np.array([1,1,0,1,1,0],bool))
        np.testing.assert_array_equal(ids,[[1,3],[4,3]])
        d=donors(np.arange(6.)[:,None],np.array([[2.]]),np.array([1,1,0,1,1,0],bool))
        np.testing.assert_array_equal(d,ids[:1])

    def test_remainder(self):
        # A mismatch of forests must never be mistaken for an effect of a missing article.
        a=np.zeros((40,2));x=np.arange(40.)[:,None];ix=np.array([[0,10],[35,39],[0,39]])
        info=estimate(a,a[:3],(x[:,0]>=20).astype(int),x,np.array([[39.],[1.],[38.]]),
                  ix,np.array([True,True,False]),2,22)
        r={k:v[None]for k,v in info.items()}
        r['available']=np.array([True,True,False])
        self.assertGreater(change(r,'current')[0,0,1],0.)
        for kind in OPERATIONS:
            np.testing.assert_array_equal(change(r,kind)[:,2],0.)
            self.assertLessEqual(np.ptp(change(r,kind),axis=-1).max(),2.0000001)
        p=np.array([[[.6,.4],[.4,.6],[.6,.4]]])
        z=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p))
        plan=(np.ones(3,int),np.ones(3,bool),np.array([True,False,True]))
        out=issue(z,{1:r},plan,'current')
        np.testing.assert_array_equal(out['observed'],[[True,False,False]])
        np.testing.assert_array_equal(out['p'][:,1:],p[:,1:])
        np.testing.assert_array_equal(issue(z,{1:r},plan,'current',True)['p'],p)

    def test_neutral(self):
        raw=np.array([[[.9,.1]],[[.7,.3]]])
        a=reference(np.ones((1,4)),raw)
        np.testing.assert_allclose((a*a).sum(1),2.)
