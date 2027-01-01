"""Factual checks on as-of replacements, choice receipts and exact no-op predictions."""
from value_practice import select,np
from value_isolate import delta,mapping,replace
from value_switch import history_rate
import unittest


class Replacement(unittest.TestCase):
    def test_backoff(self):
        self.assertEqual(select(dict(subject=12,experienced=0)),'subject')
        self.assertEqual(select(dict(subject=12,experienced=12)),'experienced')

    def test_no_cross_issuer_same_time_or_future(self):
        z=dict(times=np.array([1,2,2,3,5]))
        ix=np.arange(5)
        d=dict(issuer=np.array(['A','B','A','B','A']),i=ix,time=np.array([0,1,1,2,4]),key=ix)
        m=mapping(z,d,ix)
        np.testing.assert_array_equal(m[1],[-1,-1,0,1,2])
        np.testing.assert_array_equal(m[4],-1)

    def test_recenter_with_todays_prior(self):
        x=np.array([[.25,2.]])
        m=np.array([[True,False]])
        b=np.eye(2)
        np.testing.assert_allclose(delta(x,m,np.array([[.8,.1]]),b),[[-.55,0.]])
        np.testing.assert_allclose(delta(x,m,x,b),0.)

    def test_no_query_no_change(self):
        p=np.tile([.55,.45],(3,3,1))
        z=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p))
        request=np.tile([-1,0,0],(3,1))
        obs=np.tile([0,1,0],(3,1)).astype(bool)
        v=dict(request=request,asked=request>=0,observed=obs,step=obs*1.)
        a=replace(z,v,np.array([[1],[0],[-1]]),np.array([[0.,1.],[0.,-1.]]))
        np.testing.assert_array_equal(a['pred'][0],[0,1,0])

    def test_decline_after_cost(self):
        gain=np.array([[[0.,-.2,-.5]]]*3)
        h=dict(valid=np.ones((3,1),bool),delta=np.zeros((3,1,2)),proper=gain)
        ctx=dict(h=h,weights=np.ones((2,3)))
        v=history_rate(ctx,np.zeros(2,int),np.ones(2,bool),np.zeros((2,2)),'proper')
        np.testing.assert_array_equal(v,0.)


if __name__=='__main__':unittest.main()
