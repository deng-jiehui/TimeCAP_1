"""Bid eligibility must depend on a hypothetical answer, not a current observation."""
import unittest
import numpy as np
from value_polarity import decode,combine,TASKS
from value_dissent import triangle
from value_direction import order,serve,price


class DirectionChecks(unittest.TestCase):
    def test_reverse(self):
        t=TASKS[3]
        self.assertEqual(decode(t,'reverse','AC / B'),decode(t,'natural','CA / B'))
        self.assertIsNone(decode(t,'natural','C / C / B'))
        self.assertIsNone(decode(t,'natural','BB / NONE'))
        self.assertEqual(decode(t,'reverse','C / NONE'),[[0],[]])

    def test_no_basis(self):
        for pair in [[None,[[0],[]]],[[[0],[]],[[1],[]]],[[[0],[0]],[[0],[0]]]]:
            self.assertFalse(combine(pair,2).any())
        v=combine([[[0,1],[]],[[1],[]]],3)
        self.assertEqual(np.argmax(v[0]),1)
        self.assertFalse(v[1].any())

    def test_surprise(self):
        q=np.array([[[.5,-.5],[0.,0.]]])
        x=np.array([[1.],[-1.],[.1],[.2]])
        z=triangle(x,np.array([[1.],[-1.],[-.1],[2.]]),q)
        np.testing.assert_allclose(z[:,0,0],[.5,0.,0.,.1])
        np.testing.assert_allclose(z.sum(-1),0.)

    @staticmethod
    def routine():
        p=np.tile(np.array([[.6,.4],[.99,.01]]),(3,1,1))
        return dict(p=p,off=np.zeros_like(p),slope=np.ones_like(p),pred=p.argmax(-1))

    def test_attainable(self):
        z=self.routine()
        sign=np.array([[[-.5,.5]],[[0.,0.]]])
        np.testing.assert_array_equal(order(z,np.ones(1),sign,'realizable'),[0,-1])
        np.testing.assert_array_equal(order(z,np.zeros(1),sign,'fixed'),[-1,-1])
        np.testing.assert_array_equal(order(z,np.ones(1),-sign,'realizable'),[-1,-1])

    def test_cost_and_missing(self):
        z=self.routine();q=np.array([0,0]);ok=np.ones((2,1),bool)
        v=np.array([[[-.5,.5]],[[-.5,.5]]])
        ok[1]=False
        for blocked,hide in [(True,False),(False,True),(False,False)]:
            x=dict(challenge=np.array([1.-blocked]),defend=np.ones(1))
            r=serve(z,q,q>=0,v,ok,x,'side',hide)
            np.testing.assert_array_equal(r['request'][0],q)
            np.testing.assert_array_equal(r['observed'][0],[True,False])
            np.testing.assert_array_equal(r['p'][:,1],z['p'][:,1])
            if hide or blocked:np.testing.assert_array_equal(r['p'],z['p'])
            else:self.assertTrue(np.all(r['p'][:,0,1]>.5))

    def test_unlicensed(self):
        x={k:np.ones(3)for k in ['alter','g','v','size','paired','f','early','late','fix']}
        x.update(licensed=np.array([False,True,True]),repeated=np.ones(3,bool),old=np.array([0.,1.,0.]),
                 harm=np.zeros(3))
        np.testing.assert_array_equal(price(x,'replicated'),[0.,0.,.5])


if __name__=='__main__':unittest.main()
