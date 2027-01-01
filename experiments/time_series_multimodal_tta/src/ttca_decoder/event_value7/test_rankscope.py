import unittest
from value_rankscope import blend,transport,quantile,empirical,clr,np


class TestCausalRank(unittest.TestCase):
    def test_reference(self):
        tests=np.array([[[1.,3.],[1.,2.],[4.,1.]]])
        point=np.array([[[1.,2.]]])
        q=empirical(tests,point)
        np.testing.assert_allclose(q,[[.375,.5]])
        np.testing.assert_allclose(quantile(tests,q),[[1.,2.]])

    def test_later_data_do_not_enter(self):
        g=np.random.default_rng(2026)
        x=g.normal(size=(3,28,3))
        y=g.normal(size=x.shape)
        clock=np.arange(28)//2
        days=np.arange(10,20)
        saved=transport(y,x,days,clock)
        y[:,20:]=100.
        x[:,20:]=-100.
        after=transport(y,x,days,clock)
        for a,b in zip(saved,after):np.testing.assert_equal(a,b)
        self.assertEqual(int(saved[2][1]),10)

    def test_zero_observation(self):
        g=np.random.default_rng(2026)
        x=g.dirichlet([1.,2.],size=(3,24))
        p=g.dirichlet([2.,1.],size=(3,24))
        ix=np.arange(11,24)
        choices,n=blend(p,x,x,ix,np.arange(24))
        for m,(a,b)in choices.items():
            np.testing.assert_allclose(a,b,rtol=1e-10)
            np.testing.assert_allclose(a.sum(-1),1.)
        self.assertEqual(int(n[0]),11)
