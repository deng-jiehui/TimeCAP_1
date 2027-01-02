"""Combination invariants with no predictions or labels from the experimental runs."""
import unittest
import numpy as np
from scipy.special import softmax
import value_topicunion as u


class Union(unittest.TestCase):
    def setUp(self):
        self.p=np.tile([.6,.3,.1],(3,6,1))
        self.q=softmax(np.log(self.p)+[.3,-.1,-.2],axis=-1)
        self.r=softmax(np.log(self.p)+[-.3,.1,.2],axis=-1)

    def test_refusal(self):
        for k in (u.DEFAULT,u.REPLACE,u.UNPROTECTED,u.CONTROL):
            np.testing.assert_array_equal(u.merge(self.p,self.p,self.q,k),self.q)
            np.testing.assert_array_equal(u.merge(self.p,self.q,self.p,k),self.q)
            np.testing.assert_array_equal(u.merge(self.p,self.p,self.p,k),self.p)

    def test_duplicate(self):
        np.testing.assert_array_equal(u.merge(self.p,self.q,self.q),self.q)
        self.assertFalse(np.allclose(u.merge(self.p,self.q,self.q,u.UNPROTECTED),self.q))

    def test_counter(self):
        np.testing.assert_allclose(u.merge(self.p,self.q,self.r),self.p)
        np.testing.assert_array_equal(u.merge(self.p,self.q,self.r,u.CONTROL),self.p)
        np.testing.assert_array_equal(u.merge(self.p,self.q,self.r,u.REPLACE),self.q)

    def test_order_independence(self):
        r=softmax(np.log(self.p)+[.1,.1,-.2],axis=-1)
        a=u.merge(self.p,self.q,r)
        np.testing.assert_allclose(a,u.merge(self.p,r,self.q))
        np.testing.assert_allclose(a.sum(-1),1.)
        self.assertTrue((a>0).all())

    def test_permutation(self):
        i=[1,2,0]
        a=u.merge(self.p,self.q,self.r)
        np.testing.assert_allclose(u.merge(self.p[...,i],self.q[...,i],self.r[...,i]),a[...,i])


if __name__=='__main__':unittest.main()
