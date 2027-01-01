import unittest
import numpy as np
from value_repeatable import periods,stable,lead
from value_surprise import principal,weights,conditioned,dedupe
from value_native import move,risk


class Native(unittest.TestCase):
    def test_renewal(self):
        when=np.array([0,1,2,3,3,5,6,7,8,9])
        end=when+2
        a,b=periods(when,end,True)
        self.assertFalse((a&b).any())
        self.assertLess(max(end[a]),min(when[b]))
        self.assertTrue((~(a|b)).any())
        reward=np.ones((len(a),2,4))
        reward[:,:,0]=0.
        reward[b,0]=-reward[b,0]
        w=np.ones((2,len(a)))
        actual=stable(w,reward,reward*0.,(a,b),0.)
        self.assertTrue((actual['level'][:,0]==0).all())
        self.assertTrue((actual['level'][:,1]>0).all())
        vals,actions=risk(w,reward,(a,b))
        self.assertTrue((actions[:,0]==0).all())
        self.assertTrue((actions[:,1]>0).all())

    def test_density(self):
        p=np.array([[[.3,.5,.2],[.3,.6,.1]]])
        x=np.array([[[[1.,0.],[0.,1.]],[[0.,0.],[-2.,0.]]]])
        after=move(p,x,1.)
        self.assertEqual(after.shape,x.shape[:-1]+(3,))
        np.testing.assert_array_equal(after[0,1,0],p[0,1])
        np.testing.assert_allclose(after.sum(-1),1.)
        self.assertLess(after[0,0,0,0],p[0,0,0])
        self.assertGreater(after[0,0,0,2],p[0,0,2])
        self.assertGreater(after[0,0,1,0],p[0,0,0])
        self.assertGreater(after[0,0,1,2],p[0,0,2])
        self.assertLess(after[0,1,1,2],p[0,1,2])
        self.assertTrue((after>=0).all())
        np.testing.assert_array_equal(move(p,x[:,:,0],0.),p)

    def test_batch(self):
        rng=np.random.default_rng(2026)
        p=rng.dirichlet([1.,1.],size=(3,10))
        u=rng.standard_normal((3,10,5,2))
        w=np.array([0.,.5,1.,2.])
        q=move(p,u[:,:,:,None,:],w)
        for i in range(5):
            for j,r in enumerate(w):
                np.testing.assert_allclose(q[:,:,i,j],move(p,u[:,:,i],r),atol=1.e-12)
        a=rng.standard_normal((35,8));b=rng.standard_normal((12,8))
        x,y=principal(a,b,np.ones(len(a)))
        x_,y_=principal(a,np.concatenate((b,100*b),0),np.ones(len(a)))
        np.testing.assert_allclose(x,x_)
        np.testing.assert_allclose(y,y_[:len(b)])

    def test_unit_weight(self):
        ids=np.array([2,3,3,3,6,6,6,6])
        w=weights(ids)
        for k in np.unique(ids):self.assertAlmostEqual(w[ids==k].sum(),1.)
        rows={'passage':np.array(['a','a','b','a','b','c'])}
        np.testing.assert_array_equal(dedupe(rows,np.arange(6)),[0,2,5])

    def test_empty(self):
        result=conditioned((np.zeros((10,0)),np.zeros((5,0))),np.ones(10),np.ones((10,2)))
        np.testing.assert_array_equal(result,np.zeros((5,2)))


if __name__=='__main__':unittest.main()
