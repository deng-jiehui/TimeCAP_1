import unittest
import numpy as np
from value_data import Engine,coefficients
from value_carryover import path,linear,protect,POLICIES,WINDOW
import gain


class Feedback(unittest.TestCase):
    def test_kernel(self):
        rng=np.random.default_rng(2026)
        for n,k in [(3,2),(51,3),(63,4)]:
            p=rng.dirichlet(np.ones(k),n);p[0]=np.eye(k)[0]
            labels=rng.integers(k,size=n)
            a=linear(p,labels,*gain.quadrature(WINDOW))
            b=gain.convolution(p,labels)
            np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-12)

    def test_exact_and_causal(self):
        rng=np.random.default_rng(2026)
        for k in [2,3]:
            warm=rng.dirichlet(np.ones(k),31)
            direct=rng.dirichlet(np.ones(k),84)
            prior=rng.dirichlet(np.ones(k),84)
            proposal=rng.dirichlet(np.ones(k),84);proposal[::2]=prior[::2]
            eng=Engine(warm,direct[None]);o,a=(r[0]for r in coefficients(eng,direct[None]))
            for mode,rule in enumerate(POLICIES):
                x,w=gain.quadrature(WINDOW)
                p,dec,pre,post,mix=path(warm,direct,prior,proposal,o,a,mode,x,w)
                np.testing.assert_array_equal(p[::2],prior[::2])
                np.testing.assert_array_equal(dec[0],(o+a*p).argmax(-1))
                np.testing.assert_array_equal(dec[1],gain.solve(warm,direct,p,bound=1.e12).pred)
                np.testing.assert_array_equal(dec[2],gain.solve(warm,p,p).pred)
                np.testing.assert_array_equal(dec,np.where(mix>0.,post,pre))
                if rule=='unanimous':
                    assert np.all((post[:,mix>0]!=pre[:,mix>0]).all(0))
                if rule=='always':np.testing.assert_array_equal(p,proposal)
                alt=proposal.copy();alt[58:]=prior[58:]
                b=path(warm,direct,prior,alt,o,a,mode,x,w)
                for r,s in zip([p,dec.T,pre.T,post.T,mix],[b[0],b[1].T,b[2].T,b[3].T,b[4]]):
                    np.testing.assert_array_equal(r[:58],s[:58])

    def test_single_context(self):
        a=np.array([[.6,.4],[.8,.2],[.7,.3]])
        b=np.array([[.4,.6],[.7,.3],[.6,.4]])
        args=(a,b,a.argmax(-1),b.argmax(-1))
        self.assertEqual(protect(*args,POLICIES.index('majority')),0.)
        self.assertEqual(protect(*args,POLICIES.index('fixed')),1.)
        self.assertAlmostEqual(protect(*args,POLICIES.index('limited')),.5,places=6)


if __name__=='__main__':unittest.main()
