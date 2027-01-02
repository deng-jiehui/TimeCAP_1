import unittest
import numpy as np
import value_replymargin as a
import value_marginfeedback as b
import value_marginanalysis as c
from value_family import pairs
from value_pressreader import deliver


class PriorAtRisk(unittest.TestCase):
    def test_centers(self):
        d=np.array([[0.,1.],[.5,.5],[1.,0.]])
        w=np.array([1.,2.,3.])
        self.assertTrue(np.max(abs(w@a.centered(d,w)))<1.e-10)
        np.testing.assert_allclose(a.centered(d+[1.,-1.],w),a.centered(d,w),atol=1.e-10)

    def test_constant_does_not_earn(self):
        n=24
        p=np.array([[.55,.45]]*3)
        d=(p,p*0.,p*0.+1.,p.argmax(-1))
        x=np.tile([[[-.4,.4]]],(n,1,1))
        e=a.evidence(d,x,np.ones((1,2)),np.tile([-.5,.5],(n,1)),np.ones(n))
        self.assertLess(e[0,2],0.)
        self.assertEqual(e[0,0],0.)

    def test_only_correct_response(self):
        n=24
        p=np.array([[.55,.45]]*3)
        d=(p,p*0.,p*0.+1.,p.argmax(-1))
        x=np.tile([[[-.4,.4],[.4,-.4]]],(n,1,1))
        x[n//2:]*=-1.
        labels=np.tile([-.5,.5],(n,1));labels[n//2:]*=-1.
        e=a.evidence(d,x,np.ones((2,2)),labels,np.ones(n))
        self.assertGreater(e[0,0],0.)
        self.assertEqual(e[1,0],0.)
        self.assertAlmostEqual(e[0,1],.45)
        self.assertEqual(e[0,3],n//2)
        above=np.array([[.94,.06]]*3)
        high=a.evidence((above,*d[1:]),x,np.ones((2,2)),labels,np.ones(n))
        self.assertTrue(np.all(high[:,0]==0.))

    def test_same_as_actual(self):
        rng=np.random.RandomState(a.SEED)
        n=25
        p=rng.dirichlet([2,4,3],size=3)
        shifts=rng.uniform(-.23,.23,size=(n,4,3))
        shifts[2]=np.array([a.TOL*.5,0.,-a.TOL*.5])
        amp=np.array([[0.,1.],[1.,0.],[.2,.7],[1.,1.]])
        delta,beta=a.apply(p,shifts,amp)
        self.assertTrue(np.all(delta[:,2]==0.)and np.all(beta[2]==0.))
        r=np.repeat(p[:,None],n,axis=1)
        z=dict(p=r,pred=r.argmax(-1),off=r*0.,slope=r*0.+1.)
        for j in range(4):
            v=deliver(z,np.full(n,j),dict(hit=np.ones(n,bool)),shifts[:,j],np.tile(amp[j],(n,1)))
            np.testing.assert_array_equal(r+delta[:,:,j],v['p'])

    def test_reward_change(self):
        d=dict(intro=['source'],old='search item',matching='new item',n=40,
           choices=[b.display('other',[0.,.2,-.1,6.,7.])],
           practice=dict(orders=10,used=8,flips=2,gain=.77,net=-3.))
        h=b.feedback(d,0)
        self.assertNotIn('0.7700',h)
        self.assertIn('could change class on 6/40',h)
        self.assertIn('net +20.0000',b.feedback(d,1))
        self.assertIn('net -20.0000',b.feedback(d,-1))

    def test_schedule(self):
        for t,k in pairs(c.effects()):self.assertNotEqual(t,k)
        self.assertEqual(len(set(c.ARMS)),len(c.ARMS))


if __name__=='__main__':unittest.main()
