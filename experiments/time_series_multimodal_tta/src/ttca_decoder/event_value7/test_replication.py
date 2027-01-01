"""Repeated releases and untuned transport diagnostics."""
import unittest
import numpy as np
from value_replicates import structure,pool,DURATION,PARALLEL
from value_repoll import pick_items
from value_rotation import contrast,compose,readout,transport,MINIMUM


def example(issuer='press',axis='hour',name='p',id_='1'):
    return dict(kind='metric',term=name,issuer=issuer,axis=axis,expense=2,source=id_)


class Rechecks(unittest.TestCase):
    def test_no_false_corroboration(self):
        a=example()
        self.assertEqual(list(structure([a,a,example(name='q',id_='2')])),[])
        self.assertEqual(list(structure([a,example(axis='day')],(PARALLEL,))),[])
        self.assertEqual(list(structure([a,example('new')],(DURATION,))),[])
        r,=structure([a,a,example('new',id_='2')])
        self.assertEqual(r['bill'],4)
        self.assertEqual(r['columns'],[0,2])

    def test_unknown_neither_agrees_nor_opposes(self):
        x=np.array([[np.nan,1.],[2.,-3.],[np.nan,np.nan]])
        m,n,s=pool(x,np.isfinite(x),[dict(columns=[0,1])])
        np.testing.assert_equal(m[:,0],[1.,-.5,0.])
        np.testing.assert_equal(n[:,0],[1,2,0])
        np.testing.assert_equal(s[:,0],[1,0,0])

    def test_eligible_and_stable(self):
        self.assertEqual(pick_items(np.zeros((5,3))),())
        self.assertEqual(pick_items(np.array([[0,1,0],[0,1,2]])),((1,0),(2,1)))

    def test_log_odds(self):
        p=np.array([[.2,.3,.5],[.05,.45,.5]])
        np.testing.assert_allclose(compose(contrast(p)),p)
        x=contrast(p)[None]
        v,d=transport(x,x,x[:,0],x[:,0])
        np.testing.assert_allclose(v,x[:,0])
        np.testing.assert_allclose(d,0.,atol=1.e-10)

    def test_no_future_or_tied_history(self):
        rng=np.random.default_rng(2026);n=2*MINIMUM+4
        p,q,r=[rng.dirichlet([1,1,1],size=(3,n))for j in range(3)]
        times=np.arange(n)//2
        ref=readout(p,q,r,times)
        keep=q[:,MINIMUM+1].copy()
        q[:,MINIMUM:]=q[:,MINIMUM:,::-1].copy()
        q[:,MINIMUM+1]=keep
        new=readout(p,q,r,times)
        for k,x in new.items():
            np.testing.assert_allclose(x.sum(-1),1.)
            np.testing.assert_equal(x[:,:MINIMUM],ref[k][:,:MINIMUM])
            if k in ('orthogonal','innovation','rotate','conditional'):
                np.testing.assert_equal(x[:,MINIMUM+1],ref[k][:,MINIMUM+1])
                np.testing.assert_equal(x[:,:MINIMUM],p[:,:MINIMUM])
