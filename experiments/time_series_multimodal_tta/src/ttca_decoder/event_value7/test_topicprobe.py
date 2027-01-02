"""Metamorphic tests of signed retrieval, early decisions and same-budget substitutions."""
import unittest
import numpy as np
import value_topicprobe as a
import value_topicvalue as v


class Direction(unittest.TestCase):
    def test_equivalent_contrasts(self):
        self.assertEqual(a.key('x',0,1,[(3,-1),(0,1)]),a.key('x',1,0,[(0,-1),(3,1)]))
        with self.assertRaises(AssertionError):a.key('x',0,0,[(1,1)])
        with self.assertRaises(AssertionError):a.key('x',0,1,[(1,1),(1,-1)])

    def test_signal_priority(self):
        sign,order=a.orientation(np.array([[1,7,-2],[2,-4,-3]]))
        np.testing.assert_array_equal(order,[2,0,1])
        np.testing.assert_array_equal(sign,[1,1,-1])

    def scenario(self,new):
        n=200
        y=np.arange(n)%2
        old=np.column_stack([y,1-y]).astype(float)
        p=np.full((n,2),.5)
        options=[dict(idx=[0,1],sign=[1,-1],a=0,b=1),dict(idx=[0],sign=[-1],a=0,b=1)]
        return a.update(p,y,old,p[:len(new)],np.array(new,float),options)

    def test_inversion(self):
        z=self.scenario([[1.,0.],[0.,1.],[np.nan,np.nan]])
        self.assertTrue(z['hit'][1,0])
        self.assertGreater(z['shift'][0,0,1],0)
        self.assertLess(z['shift'][1,0,1],0)
        self.assertFalse(z['hit'][-1].any())
        self.assertFalse(z['shift'][-1].any())
        self.assertFalse(z['shift'][:,1].any())
        self.assertLessEqual(np.max(np.abs(z['shift'])),a.MAXIMUM)

    def test_no_query_batch_dependence(self):
        x=self.scenario([[1,0],[0,1],[2,np.nan]])
        u=self.scenario([[1,0]])
        for k in x:np.testing.assert_allclose(x[k][:1],u[k],atol=1.e-12)

    def test_reservations(self):
        q={k:[0]for k in a.ALLAT}
        q[a.AUTO]=[2];q[a.PLAIN]=[1]
        m=dict(options=q,matched={k:{'0':1}for k in a.CROSS})
        u=v.decision(m,np.array([1,1,0],bool),np.array([[1.,0.,0.],[0.,1.,2.],[1.,0.,0.]]),np.zeros((3,3)))
        np.testing.assert_array_equal(u[a.TRUE],[0,-1,-1])
        np.testing.assert_array_equal(u[a.AUTO],[-1,2,-1])
        np.testing.assert_array_equal(u[v.FORCED],[0,0,0])
        for k in a.CROSS:np.testing.assert_array_equal(u[k],[1,-1,-1])

    def test_unsettled_never_changes_scale(self):
        n=80
        p=np.full((3,n,2),.5);labels=np.ones(n,int)
        z=dict(p=p,pred=p.argmax(-1),slope=np.ones_like(p),off=np.zeros_like(p),times=np.arange(n),
               end=np.arange(n)+1,ids=np.arange(n),y=labels)
        x=np.tile([-.1,.1],(n,1,1))
        h=a.pay(z,x)|dict(shift=x,ids=z['ids'],hit=np.ones((n,1),bool),
                          through=np.repeat([-1,19,39,59],20))
        d=v.accepted(z,h)
        self.assertFalse(d['active'][:20].any())
        self.assertTrue(d['active'][20:].all())
        h['numerator'][39:]*=-1.
        q=v.accepted(z,h)
        np.testing.assert_array_equal(d['scale'][:40],q['scale'][:40])


if __name__=='__main__':unittest.main()
