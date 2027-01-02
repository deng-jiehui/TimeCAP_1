"""Check costs and replacement on the new archive before relying on the marginal comparisons."""
import unittest
import numpy as np
from unittest.mock import patch
import value_deliverytrial as d


class Buyer(unittest.TestCase):
    def test_frozen_roles(self):
        old={d.FIXED:np.array([0,-1,-1,-1]),d.OPEN:np.array([0]*4),d.TOTAL:np.array([0]*4)}
        offers=[dict(identity=d.HIDE,arm=d.BOTH,j=1,a=1,b=0),
                dict(identity=d.CARRY,arm=d.BOTH,j=0,a=0,b=1)]
        z=dict(times=np.arange(4),ids=np.arange(4))
        bids=np.array([[0.1,0.9],[0.1,0.9],[0.6,0.5],[0.9,0.]])
        before={k:np.full((4,1),.5)for k in(d.TWO,d.UNIFORM)}
        quotes={d.TWO:bids,d.UNIFORM:bids,d.FORCE:np.ones_like(bids)}
        with patch.object(d,'forecast',return_value=(np.array([0,0,1,0]),np.array([1,1,0,1]))):
            v=d.bid('x',z,[{},{}],old,offers,quotes,before)
        np.testing.assert_equal(v[d.OFFER],[-1,1,-1,-1])
        np.testing.assert_equal(v[d.CONSERVE],[-1,1,-1,1])
        np.testing.assert_equal(v[d.LIMITED],[-1,1,-1,-1])
        np.testing.assert_equal(v[d.ANY],[-1,1,0,0])
        np.testing.assert_equal(v[d.FULL],[1,1,0,0])

    def test_zero_extra(self):
        z=dict(times=np.arange(5),ids=np.arange(5))
        x=d.bid('x',z,[],{},[],{},{})
        for k in d.PROBES:np.testing.assert_equal(x[k],[-1]*5)
        self.assertFalse(x['authorized'].any())


if __name__=='__main__':unittest.main()
