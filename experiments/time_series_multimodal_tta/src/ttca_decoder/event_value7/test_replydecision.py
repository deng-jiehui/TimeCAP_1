import unittest
import numpy as np
import value_replytrain as a
import value_replyorder as b
import value_replydecision as c
from value_pressreader import deliver
from value_incrementbook import pay


class QuestionActions(unittest.TestCase):
    def test_prompt_diff(self):
        r=dict(text='new',terms='old',context=['question'],mapping='X',typed='Y',
             history=dict(asked=21,quoted=11,received=7,net=2.,gain=.02),
             examples=[dict(label='alpha',old=[dict(profit=1.,net=4.),dict(profit=.01,net=-1.)])])
        prompts=[a.feedback(r,s)for s in [0,1,-1]]
        self.assertNotIn('0.020',prompts[0])
        self.assertIn('+0.020',prompts[1])
        self.assertIn('-0.020',prompts[2])
        self.assertTrue(all('alpha' in k and '21 previous' in k for k in prompts))

    def test_refusal(self):
        first=np.array([[-1.,0.],[1.,3.],[.2,0.],[.01,2.]])
        q={k:np.array([-1,0,-1,-1])for k in b.TWO}
        q[b.FACTUAL][1]=-1
        bad=np.array([-1,0,1,-1])
        offered=np.array([1,1,1,1],bool);stop=np.array([0,0,0,1],bool)
        extra,m=b.supplement(q,bad,offered,stop,first,first)
        self.assertFalse(m.any())
        self.assertEqual(extra[b.STOP_FREE].tolist(),[-1,0,-1,1])
        self.assertEqual(extra[b.FEWER].tolist(),[-1,1,-1,-1])
        self.assertEqual(extra[b.FORCE].tolist(),[-1,0,1,-1])
        self.assertEqual(extra[b.ALWAYS].tolist(),[-1,0,1,1])
        self.assertEqual(b.qualify(1,first[2]),(-1,b.UNPROFITABLE))
        self.assertEqual(b.qualify(-1,first[1]),(-1,b.UNRESOLVED))

    def test_prices(self):
        n=30;w=np.ones((n,4),bool)
        a=dict(gain=np.ones_like(w,float),delta=np.zeros_like(w,float),active=w)
        a['delta'][:,0]=-1.
        a['gain'][:,1]=-1.
        a['active'][2:,2]=False
        p=np.ones((n,2))*.5
        scores=b.price(a,p[:4],p)
        self.assertTrue((scores[:,:3]==0.).all())
        self.assertTrue((scores[:,3]>0.).all())

    def test_payout(self):
        rng=np.random.RandomState(b.SEED)
        n=44
        p=rng.dirichlet([2,4,3],size=(3,n))
        z=dict(p=p,pred=p.argmax(-1),y=rng.randint(0,3,n),off=p*0.,slope=p*0.+1.)
        x=rng.uniform(-.1,.1,size=(n,4,3))
        x[4]=0.
        h=dict(shift=x,hit=(np.abs(x).max(-1)>0.),**pay(z,x))
        g=np.array([[0.,1.],[1.,0.],[.5,.7],[0.,0.]])
        received=b.evaluate_actions(z,h,g)
        for j in range(4):
            d=deliver(z,np.full(n,j),dict(hit=h['hit'][:,j]),x[:,j],np.tile(g[j],(n,1)))
            ref=np.eye(3)[z['y']]
            value=.5*(((p-ref)**2).sum(-1)-((d['p']-ref)**2).sum(-1))
            net=(d['pred']==z['y'])*1.-(z['pred']==z['y'])
            np.testing.assert_allclose(received['gain'][:,j],value.mean(0),atol=1.e-10)
            np.testing.assert_allclose(received['delta'][:,j],net.mean(0))
            np.testing.assert_array_equal(received['changed'][:,j],(d['pred']!=z['pred']).any(0))
        np.testing.assert_array_equal(received['gain'][:,3],0.)

    def test_paired_hits(self):
        seen=np.array([[1,1],[1,0],[0,1],[0,0]],bool)
        u={b.TRUST:np.array([0,0,0,-1]),b.FEWER:np.array([1,1,1,-1]),b.FORCE:np.array([1,1,1,1])}
        o=c.dataflow('task',{},u,dict(seen=seen))
        self.assertEqual(o[c.MATCH].tolist(),[0,-1,-1,-1])
        self.assertEqual(o[c.REFERENCE].tolist(),[1,-1,-1,-1])
        self.assertEqual(o[c.REDACT].tolist(),[0,0,0,-1])


if __name__=='__main__':unittest.main()
