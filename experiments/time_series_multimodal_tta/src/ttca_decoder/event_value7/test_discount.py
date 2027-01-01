import unittest
import numpy as np
from value_discount import slope,maximum,trade,select,publication,LEVELS,mix
from value_analogue import predict
from value_bridge import METHODS,revise
from value_stability import mapping,BUILD


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[[.1,.7,.2],[.7,.1,.2]],[[.2,.6,.2],[.6,.1,.3]]])
        self.q=np.array([[[.7,.1,.2],[.1,.7,.2]],[[.4,.2,.4],[.0,.0,.0]]])
        self.use=np.array([[True,True],[True,False]])

    def test_proper_score(self):
        y=np.array([0,1])
        x=slope({'p':self.p},y,self.q,self.use)
        rewards=[]
        for rate in LEVELS:
            p=self.p[:,:,None]
            label=np.eye(3)[y][:,None]
            new=mix(p,self.q,self.use*rate)
            rewards.append(.5*(np.square(p-label)-np.square(new-label)).sum(-1).mean(0))
        level,gain=maximum(x)
        np.testing.assert_allclose(gain,np.max(rewards,axis=0))
        self.assertEqual(level[1,1],0.)
        self.assertTrue(np.all(trade(x,x,'extra')[0]==0.))

    def test_search_and_fallback(self):
        # Select with neither the index nor a current article.
        scores=np.array([[.25,.0],[.0,.0],[.5,.1],[.05,.2],[.0,.75]])
        d=[dict(mode=k) for k in ('initial','different')]
        ctx=dict(defs=d,score=scores)
        col,ask=select(ctx,'free')
        np.testing.assert_array_equal(col,[0,0,0,1,1])
        self.assertFalse(ask[1])
        def repeat(x):return np.repeat(np.array(x)[:,None],2,axis=1)
        ctx['a']=dict(status=repeat(['search','search','stop','empty','invalid']),
                      doc=repeat(['ok','blocked','','','']))
        ctx['ok']=np.ones_like(scores,bool)
        tried,paid,seen,measured=publication(ctx,col,ask)
        np.testing.assert_array_equal(tried,[1,0,0,1,1])
        np.testing.assert_array_equal(paid,[1,0,0,1,0])
        np.testing.assert_array_equal(measured,seen)
        np.testing.assert_array_equal(seen,[1,0,0,0,0])

    def test_shadow(self):
        x=np.array([[1.,1.],[-1.,-1.],[1.,0.],[0.,1.]])
        p=np.tile(self.p[0],(2,1))
        q=self.p[1]
        y=np.array([0,2,0,1])
        a=predict(p,q,x,x[:2],y,np.ones(4))
        b=predict(p,q,x,x[2:],y,np.ones(4))
        np.testing.assert_array_equal(a['blind'],b['blind'])
        self.assertTrue((a['context']!=b['context']).any())

    def test_identical(self):
        level=np.array([[.5,.0],[.5,.0]])
        for method in METHODS:
            current=revise(self.p,self.q,self.p,level,method)
            np.testing.assert_array_equal(current[:,1],self.p[:,1])
            np.testing.assert_allclose(current.sum(-1),1.)
            self.assertGreaterEqual(current.min(),0.)
            if method in ('raw','shadow'):continue
            fixed=revise(self.p,self.q,self.q,level,method)
            np.testing.assert_array_equal(fixed,self.p)

    def test_clock(self):
        p=np.tile(self.p[0],(2,1))
        q=np.tile(self.p[1],(2,1))
        use=np.array([True,True,True,False])
        q[-1]=p[-1]
        clock=np.array([0,1,1,2])
        for method in BUILD:
            a=mapping(p,q,use,clock,method)
            np.testing.assert_array_equal(a[~use],p[~use])
            u=q.copy()
            u[1]=[1.,0.,0.]
            b=mapping(p,u,use,clock,method)
            np.testing.assert_array_equal(a[[0,2]],b[[0,2]])
            np.testing.assert_allclose(a.sum(-1),1.)


if __name__=='__main__':unittest.main()
