import unittest
from unittest.mock import patch
import numpy as np
from value_family import pairs
import value_postreview as a


class Returned(unittest.TestCase):
    def case(self):
        self.q=np.array([[1,0],[0,0],[1,-1]])
        self.g={'x':np.array([[[.1,0.],[.1,0.]],[[0.,0.],[0.,0.]]]),
                'seen':np.ones((2,2),bool)}
        self.h=[dict(t='test',i=0,j=0),dict(t='test',i=0,j=1)]

    def test_no_cross_read(self):
        self.case()
        i=a.matched('test',self.q,self.g,self.h)
        self.assertEqual(i.tolist(),[[1,-1],[0,-1],[1,-1]])
        z=a.decide(i,np.array([[9.,0.],[.2,-5.],[-.1,.3]]))
        self.assertEqual(z.tolist(),[[False,False],[True,False],[True,False]])
        with self.assertRaises(AssertionError):a.matched('test',self.q,self.g,self.h[:1])
        with self.assertRaises(AssertionError):a.matched('test',self.q,self.g,self.h+self.h)

    def test_hold(self):
        z={'p':np.array([[[.37,.63],[.5,.5]]]),'pred':np.array([[1,0]])}
        proposal=dict(p=np.array([[[.58,.42],[.34,.66]]]),pred=np.array([[0,1]]),
            step=np.array([[.21,.16]]),observed=np.ones((1,2),bool),request=np.array([[1,0]]))
        with patch.object(a,'strict'):
            k=a.filter_(z,proposal,np.array([[True,False]]))
            self.assertEqual(k['pred'].tolist(),[[0,0]])
            self.assertEqual(k['step'].tolist(),[[.21,0.]])
            np.testing.assert_array_equal(k['p'][0,1],z['p'][0,1])
            np.testing.assert_array_equal(k['request'],proposal['request'])

    def test_declared(self):
        self.assertEqual(set((*a.COMPOSE,*a.LINKS,*a.REFERENCES)),
                         {k for p in pairs(a.effects())for k in p})


if __name__=='__main__':unittest.main()
