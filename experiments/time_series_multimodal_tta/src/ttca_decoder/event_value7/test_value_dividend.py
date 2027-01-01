import unittest
import numpy as np
from sklearn.metrics import f1_score
from value_dividend import additive,quadratic
from value_kinship import neighbors,distance
from value_bidder import fraction,scored


class Dividend(unittest.TestCase):
    def test_whole_population(self):
        rng=np.random.default_rng(13)
        for k in [2,3]:
            for distinct in [1,k]:
                y=rng.integers(distinct,size=31)
                a=rng.integers(k,size=(3,31))
                b=rng.integers(k,size=(3,31,5))
                b[:,:,0]=a
                d=additive(y,a,b,k)
                np.testing.assert_array_equal(d[:,:,0],0.)
                opts=dict(average='macro',labels=np.arange(k),zero_division=0)
                for j in range(5):
                    for seed in range(3):
                        expected=f1_score(y,b[seed,:,j],**opts)-f1_score(y,a[seed],**opts)
                        self.assertAlmostEqual(d[seed,:,j].mean(),expected)

    def test_convex_transfer(self):
        rng=np.random.default_rng(8)
        y=rng.integers(3,size=22)
        p=rng.dirichlet([2.,3.,4.],(3,22))
        q=rng.dirichlet([2.,3.,4.],(3,22,4))
        q[:,:,1]=p
        l,c=quadratic(y,p,q)
        alpha=fraction(l,c)
        reward=alpha*l-alpha**2*c
        np.testing.assert_array_equal(alpha[:,:,1],0.)
        for a in np.linspace(0.,1.,17):
            base=p[:,:,None,:]
            truth=np.eye(3)[y][None,:,None]
            test=a*q+(1.-a)*base
            improve=.5*((truth-base)**2-(truth-test)**2).sum(-1)
            np.testing.assert_allclose(improve,a*l-a*a*c,atol=1e-14)
            self.assertTrue((reward+1e-12>=improve).all())

    def test_chronology(self):
        r=np.random.default_rng(44)
        x=r.normal(size=(84,5))
        u=r.normal(size=(9,5))
        a=neighbors(distance(x,u))
        b=neighbors(distance(x,u[:3]))
        np.testing.assert_array_equal(a[:3],b)
        np.testing.assert_allclose(a.sum(1),1.)
        np.testing.assert_allclose(-(a*np.log(a)).sum(1),.5*np.log(len(x)),atol=1e-6)
        np.testing.assert_allclose(neighbors(np.ones((2,4))),.25)

    def test_no_value(self):
        shape=(3,7,2)
        q=dict(used_view=np.ones((3,2),bool),valid=np.ones(2,bool),credit=np.ones(shape),
              sign=np.ones(shape),linear=np.ones(shape),variance=np.ones(shape)*2.)
        w=np.ones((3,7))/7.
        np.testing.assert_array_equal(scored(w,q,'joint')[0],0.)
        p,a=scored(w,q,'joint',portion=True)
        np.testing.assert_allclose(a,.25)
        np.testing.assert_allclose(p,.125)
        q['valid'][:]=False
        np.testing.assert_array_equal(scored(w,q,'joint',portion=True)[0],0.)
