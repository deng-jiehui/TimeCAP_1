"""Past-only fitting, zero treatment when absent, and a measurement both predictable and relevant."""
import unittest
import numpy as np
import value_bottleneck as b
import value_backcast as q
import value_appraise as a


class Boundary(unittest.TestCase):
    def test_truncation(self):
        n=95
        c=np.ones((n,1));m=np.ones((5,1))
        x=np.arange(n,dtype=float)[:,None]
        u=np.arange(5.)[:,None]
        h,o=b.basis(c,m,x,u)
        ua=np.r_[u,np.full((830,1),1.e9)]
        hb,ob=b.basis(c,np.ones_like(ua),x,ua)
        np.testing.assert_array_equal(h,hb[:len(h)])
        np.testing.assert_array_equal(o,ob[:len(o)])

    def test_linear_case(self):
        n=240
        v=np.tile([1.,-1.],n//2)
        outcomes=(v==1.).astype(int)
        p=np.full((n,2),.5)
        prior=b.prior(dict(y=outcomes,p=p),v[:,None],np.ones(n,bool))
        x=np.r_[v,1.,-1.,0.][:,None]
        valid=x.ravel()!=0.
        y,linear,w=b.transport(x,valid,prior,n)
        self.assertTrue(y[0,1]>y[0,0] and y[1,1]<y[1,0])
        self.assertTrue(abs(w[0,0]-1.)<.05)
        self.assertTrue(np.all(linear[2]==0.)and np.all(y[2]==0.))
        with self.assertRaises(AssertionError):b.transport(x,valid,prior,n+1)
        xx=np.column_stack([np.tile([1.,1.,-1.,-1.],n//4)])
        flat=b.prior(dict(y=outcomes,p=p),xx,np.ones(n,bool))
        self.assertTrue(np.allclose(b.transport(x,valid,flat,n)[0],0.))

    def test_ranking(self):
        u=dict(profit=.01,skill=.2,f=.005)
        self.assertGreater(q.price(u,'verified'),0.)
        for k in u:self.assertEqual(q.price(u|{k:-.01},'verified'),0.)
        self.assertEqual(q.price(u|{'skill':0.},'forecast'),.01)
        self.assertGreater(q.price(u|{'f':0.},'proper'),0.)
        self.assertLess(a.gain(np.array([1.]),np.array([-1.]),np.array([True]))['g'],0.)

    def test_keep(self):
        p=np.tile([[[.51,.49]]],(3,4,1))
        z=dict(p=p,off=np.zeros_like(p),slope=np.ones_like(p),pred=p.argmax(-1))
        d=np.array([[0.,0.],[0.,0.],[0.,0.],[-1.,1.]])
        item=q.delivery(z,np.array([-1,0,0,0]),np.array([False,True,True,True]),
                       np.array([False,False,True,True]),d)
        np.testing.assert_array_equal(item['p'][:,:3],p[:,:3])
        self.assertTrue(np.all(item['pred'][:,-1]==1))
        with self.assertRaises(AssertionError):
            q.delivery(z,np.full(4,-1),np.zeros(4,bool),np.zeros(4,bool),d)


if __name__=='__main__':unittest.main()
