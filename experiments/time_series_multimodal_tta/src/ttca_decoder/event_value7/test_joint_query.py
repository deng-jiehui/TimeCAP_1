"""The compiled policy treats every admissible qualitative reply, including no evidence, equally."""
import unittest
import numpy as np
from value_decisiontree import insertion_points,simplify
from value_invoice import matched
from value_factorials import DIRECTIONS
from value_streamtext import lexical


class Branches(unittest.TestCase):
    def test_sufficient_ranks(self):
        old=np.array([1.,1.,2.,10.,np.nan])
        x=insertion_points(old)
        actual=np.array([0.,1.,1.1,2.,9.4,10.,20.])
        def positions(col):
            return np.searchsorted(old[:4],col,'left')+np.searchsorted(old[:4],col,'right')
        np.testing.assert_equal(positions(x),positions(actual))
        self.assertEqual(insertion_points(np.full(8,np.nan)).size,0)

    def test_integer_unique(self):
        x=1.
        self.assertEqual(len(insertion_points(np.r_[x,np.nextafter(x,2.)])),4)

    def test_reply_zero(self):
        a=np.array([[1,1,1],[1,1,1]])
        b=np.array([[1,1,1],[0,1,1]])
        self.assertEqual(simplify([a,a],[0,1],[False]*2)[0],False)
        self.assertEqual(simplify([a,b],[0,1],[False]*2)[0],True)
        self.assertEqual(simplify([b,b],[0,1],[False]*2)[0],True)
        self.assertEqual(simplify([b,b],[2,2],[False]*2)[0],False)
        self.assertEqual(simplify([b,b],[2,2],[False,True])[0],True)
        self.assertEqual(simplify([a,b[::-1]],[1,1],[False]*2)[0],True)

    def test_caps_keep_all_rows(self):
        a=np.array([0,1,4,30,55,0])
        b=np.array([0,0,5,4,8,1])
        c=np.array([1,1,8,2,19,0])
        got=matched(dict(a=a,b=b,c=c),('a','b','c'))
        np.testing.assert_equal(got,[0,0,4,2,8,0])

    def test_factorial_geometry(self):
        y=np.array([2.,3.,5.,11.])
        self.assertAlmostEqual(np.dot(y,DIRECTIONS['topic']),5.5)
        self.assertAlmostEqual(np.dot(y,DIRECTIONS['language']),3.5)
        self.assertAlmostEqual(np.dot(y,DIRECTIONS['interaction']),5.)


if __name__=='__main__':unittest.main()
