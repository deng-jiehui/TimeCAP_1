import unittest
import numpy as np
from value_clueprior import repeat


class Reuse(unittest.TestCase):
    def test_skip_and_no_same_time_handoff(self):
        v=repeat(np.array([0,1,2,3,3,4,5]),np.array([-1,6,6,5,7,-1,12]))
        np.testing.assert_equal(v,[[-1,-1],[6,6],[6,6],[6,6],[6,6],[-1,-1],[6,7]])

    def test_calendar_order(self):
        with self.assertRaises(AssertionError):repeat(np.array([1,0]),np.array([4,3]))

    def test_first_batch(self):
        v=repeat(np.array([0,0,1]),np.array([6,7,4]))
        np.testing.assert_equal(v,[[6,6],[7,7],[6,7]])


if __name__=='__main__':unittest.main()
