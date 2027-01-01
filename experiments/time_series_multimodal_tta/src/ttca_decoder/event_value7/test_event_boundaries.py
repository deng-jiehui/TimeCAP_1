"""Verify that counterexample search cannot change a forecast without evidence."""
import unittest

import numpy as np
from value_boundaries import (AMOUNT, BOUND, OPPOSE, correction, groups, interval,
                              limits_, logbook, quote, status)
from value_rebuttal import handle


class TestBoundaries(unittest.TestCase):
    def test_separation(self):
        raw = np.array([-1, 0, 1, 2, 3, 4, 5])
        s = status(raw)
        np.testing.assert_equal(s, [-1, 0, 1, 1, 2, 2, 3])
        np.testing.assert_equal(groups(raw).sum(0), [2, 2, 1, 1])
        np.testing.assert_equal(handle(s, 'hidden'), [-1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_equal(handle(s, 'only_support'), [-1, 0, 1, 1, 0, 0, 3])
        np.testing.assert_equal(handle(s, 'now'), s)

    def test_no_missing_negative(self):
        d = np.array([[-1, 3], [3, -1], [1, 5], [-1, 0]])
        a = logbook(d, np.ones_like(d), np.full(d.shape, .5))
        np.testing.assert_equal(a['n'], [[1, 1, 0, 0], [0, 1, 1, 1]])
        np.testing.assert_equal(a['expected'], a['n']*.5)
        np.testing.assert_equal(interval(a)[2], [False, False])
        np.testing.assert_equal(limits_(0., 0., 1.96), (0., 1.))

    def test_no_extrapolation(self):
        table = dict(n=np.array([[252, 63], [10, AMOUNT-1], [40, 40]]),
                     hits=np.array([[126, 4], [10, 0], [20, 20]]))
        low,high,valid = interval(table)
        np.testing.assert_equal(valid, [1, 0, 0])
        direct,rebut = correction(np.array([.9,.001,.5]), low, high, OPPOSE)
        np.testing.assert_equal(direct, 0.)
        np.testing.assert_allclose(rebut, [-BOUND,0.,0.])
        self.assertLess(high[0], low[0])

    def test_no_value_of_information(self):
        p = np.array([[[.98,.02]],[[.96,.04]]])
        z = dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p))
        table = dict(n=np.array([[252,63]]), hits=np.array([[126,4]]),
                     mu=np.full((1,1,4),.25),availability=np.ones(1))
        _,_,value,valid = quote(z, np.array([1]), table, side=OPPOSE)
        self.assertTrue(valid[0])
        np.testing.assert_array_equal(value, 0.)


if __name__=='__main__':
    unittest.main()
