import unittest
import numpy as np
from value_restate import replay,HISTORY
from gain import solve


class Sequential(unittest.TestCase):
    def test_replay(self):
        rng=np.random.default_rng(2026)
        for k in (2,3):
            warm=rng.dirichlet(np.ones(k),9)
            p=rng.dirichlet(np.ones(k),29)
            q=rng.dirichlet(np.ones(k),29)
            q[::4]=p[::4]
            d=replay(warm,p,dict(p=p,q=q,other=q))
            np.testing.assert_array_equal(d['q']['autonomous'],solve(warm,q,q).pred)
            np.testing.assert_array_equal(d['p']['base'],solve(warm,p,p).pred)
            for m in ('joint','actions','base'):
                np.testing.assert_array_equal(d['q'][m][::4],d['p']['base'][::4])
            for m in d['q']:np.testing.assert_array_equal(d['q'][m],d['other'][m])
            # Decisions at a past date must ignore all future revisions.
            cut=replay(warm,p[:17],dict(q=q[:17]))['q']
            for m,a in cut.items():np.testing.assert_array_equal(a,d['q'][m][:17])
