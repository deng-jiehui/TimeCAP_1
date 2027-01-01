import unittest
import numpy as np
import value_foilscan as a
import value_casebook as c


class Counterfactuals(unittest.TestCase):
    def test_definition(self):
        x=np.array([['light rain','rain','snow','moderate rain','very heavy rain','mist']])
        out=c.parse(x)
        np.testing.assert_array_equal(out['positive'],[[0,1,0,1,1,0]])
        np.testing.assert_array_equal(out['wet'],[[1,1,0,1,1,0]])

    def test_missing_side(self):
        x=a.frozen([dict(a='ignored',b='',valid=False)],{})
        self.assertEqual(x.shape,(1,2,2,a.WIDTH))
        self.assertFalse(x.any())

    def test_selection(self):
        n=len(a.AUTO)-1
        actions=np.zeros((2,2,2,2))
        actions[:,0,:,0]=1.
        actions[:,1,:,1]=1.
        X=np.array([[.9,.1],[.8,.8],[.1,.95]])
        auto=np.array([[1.,0.],[0.,1.],[1.,1.],[0.,0.]])
        idx=a.choose(np.arange(len(X)),np.array([20,30,10]),50,actions,np.array([True,False]),auto,X)
        self.assertEqual(n,len(auto))
        np.testing.assert_array_equal(idx[0,:4],[0,2,1,2])
        np.testing.assert_array_equal(idx[0,-5:],[0,2,1,-1,2])
        self.assertTrue(np.all(idx[1]==-1))
        with self.assertRaises(AssertionError):
            a.choose(np.arange(len(X)),np.array([20,50,10]),50,actions,np.ones(2,bool),auto,X)

    def test_read_exactly_returned(self):
        f=np.zeros((1,2,2,2))
        f[0,0,0]=[1.,0.]
        f[0,1,0]=[0.,1.]
        X=np.array([[.8,.2],[.4,.6],[.1,.9]])
        Y=np.array([[.3,.7],[.7,.3],[.1,.9]])
        d=np.array([[[0,1,-1]]])
        a1=a.score(d,f,X,lambda ids:Y[ids])
        X[2,:]=50.;Y[2,:]=50.
        a2=a.score(d,f,X,lambda ids:Y[ids])
        np.testing.assert_array_equal(a1,a2)
        np.testing.assert_allclose(a1[0,0],[[.8,.2,.3,.7],[.4,.6,.7,.3],[0.,0.,0.,0.]])


if __name__=='__main__':unittest.main()
