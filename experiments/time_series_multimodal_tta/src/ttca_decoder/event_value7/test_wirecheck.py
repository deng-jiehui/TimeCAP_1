import unittest
import numpy as np
from value_wirecheck import combine,project


class Exchanges(unittest.TestCase):
    def test_source_switch_also_switches_context(self):
        a=dict(key=np.full((2,2),'a'),rating=np.zeros((2,2,5)),match=np.arange(4).reshape(2,2))
        b=dict(key=np.full((2,2),'b'),rating=np.ones((2,2,5)),match=np.full((2,2),7))
        flag=np.eye(2,dtype=bool)
        out=combine(a,b,flag)
        self.assertEqual(out['key'].tolist(),[['b','a'],['a','b']])
        np.testing.assert_equal(out['rating'].sum(-1),flag*5)
        np.testing.assert_equal(out['match'],[[7,1],[2,7]])
        np.testing.assert_equal(a['match'],np.arange(4).reshape(2,2))
        v=project(out,[1,0])
        np.testing.assert_equal(v['rating'],out['rating'][:,::-1])

    def test_incompatible(self):
        with self.assertRaises(AssertionError):
            combine(dict(x=np.zeros((2,3))),dict(x=np.zeros((2,3,1))),np.zeros((2,3),bool))


if __name__=='__main__':unittest.main()
