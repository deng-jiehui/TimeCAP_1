"""Causal checks for repeated external issues and reversible decision changes."""
from value_pagetrial import np,credits,DAYCOUNT,VERSIONS,classes,revised,softmax,FLIP,opinion,select
import unittest


class DecisionTest(unittest.TestCase):
    def test_invoice_once_per_version(self):
        ids=np.array([['a','e'],['b','e'],['b','f'],['b','']])
        seen=ids!=''
        np.testing.assert_allclose(credits(ids,seen,VERSIONS).sum(0),[2,2])
        np.testing.assert_allclose(credits(ids,seen,DAYCOUNT).sum(0),[4,3])

    def test_adoption_requires_a_pivot(self):
        p=np.asarray([[[.8,.2],[.95,.05],[.6,.4]]])
        z=dict(p=p,off=np.zeros_like(p),slope=np.ones_like(p),pred=np.zeros((1,3),int))
        changes=np.asarray([[[-1.,1.]],[[.1,-.1]],[[0.,0.]]])
        q,labels=revised(z,changes,np.full(3,.4),FLIP)
        np.testing.assert_equal(labels[0,:,0],[1,0,0])
        np.testing.assert_equal(q[0,1:,0],p[0,1:])
        z['off'][0,0,1]=.5
        np.testing.assert_array_equal(revised(z,changes,np.full(3,.4),FLIP)[0][0,:,0],p[0])

    def test_order_agreement(self):
        a=np.asarray([[[.8,.1,.1],[.2,.3,.5]],[[.2,.8,0],[.8,.2,0]],[[1.,0,0],[1.,0,0]]])
        answer=opinion(a)
        self.assertEqual(answer['possible'].tolist(),[False,True,True])
        self.assertEqual(answer['direct'].tolist(),[False,False,True])

    def test_budget(self):
        d=dict(n=3,expense=np.array([3,2,3]))
        s=np.array([[1.,2.,3.],[1.,2.,4.],[2.,5.,0.]])
        self.assertEqual(select(d,s,priced=np.array([-1,1,0])).tolist(),[-1,1,0])
