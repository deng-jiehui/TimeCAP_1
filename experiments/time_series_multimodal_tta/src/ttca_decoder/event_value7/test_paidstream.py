import unittest
from unittest.mock import patch
from value_paidstream import (np,ledger,roll,old_rows,slices,initial,extended,segment,paid,
        VALID,posterior,spend)
from value_classvalue import response,advantage,prior_variance
from value_classveto import censor


class ObservedOnly(unittest.TestCase):
    def test_cut(self):
        z=dict(ix=np.arange(7),times=np.array([1,1,1,3,4,5,5]),end=np.arange(7)+1)
        self.assertEqual([len(q)for q in slices(z,2)],[3,2,2])
        book=ledger(z);book['act'][:]=[0,-1,3,1,-1,0,0]
        np.testing.assert_array_equal(old_rows(book,z['ix'],4),[0,2])
        np.testing.assert_array_equal(old_rows(book,z['ix'],3),[0])

    def test_feedback(self):
        z=dict(ix=np.arange(3),times=np.arange(3),end=np.arange(3)+1,p=np.full((3,3,2),.5))
        z['off']=np.zeros_like(z['p']);z['slope']=np.ones_like(z['p'])
        z['pred']=posterior(z,z['p'])
        stamp=ledger(z);stamp['act'][:]=[0,-1,1];stamp['taken'][0]=True
        h=dict(keys=['q','r'],moves=np.ones((3,2,2))*.2,active=np.ones((3,2),bool),
               evidence={'hit':np.ones((3,2),bool)})
        h['moves'][:,:,0]=0.
        use=np.array([0,2])
        with patch('value_paidstream.training',return_value=np.array([1,1,0])):
            q=roll(z,'x',h,stamp,use)
            only=roll(z,'x',h,stamp,use,True)
            self.assertEqual(q['active'].sum(),2)
            self.assertEqual(np.count_nonzero(only['brier']),1)
            self.assertGreater(q['brier'][0,0],0.)
            self.assertLess(q['brier'][1,1],0.)
            h['moves'][0,1]=np.nan;h['moves'][2,0]=np.nan;h['moves'][1]=np.nan
            h['active'][0,1]=False;h['active'][2,0]=False
            next_=roll(z,'x',h,stamp,use)
            for f in VALID:np.testing.assert_array_equal(next_[f],q[f])
        with self.assertRaises(AssertionError):paid(h,np.array([1]),np.array([-1]),2)

    def test_value(self):
        g=np.array([[[.1,-.2],[.1,-.2],[0.,0.]]])
        x=response(g,np.array([[True,False,True]]))
        np.testing.assert_array_equal(x,[[0,-1,-1]])
        p=np.array([[[.55,.45]]])
        z=dict(p=p,pred=np.array([[0]]),off=p*0.,slope=np.ones_like(p))
        w=advantage(z,np.array([[[[0.,0.],[0.,.5]]]]))
        self.assertEqual(w[0,0,0],0.)
        self.assertGreater(w[0,0,1],0.)
        np.testing.assert_allclose(prior_variance(p[0]).sum(-1),0.,atol=1.e-12)
