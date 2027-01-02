"""Counterfactual action and report accounting, including the no-search branch."""
import unittest
import numpy as np
from value_incrementorder import schedule
import value_incrementcontrol as c
from value_family import pairs


class Counterfactual(unittest.TestCase):
    def test_pair(self):
        states=[dict(status=k,top=i)for i,k in enumerate([c.IDLE,'invalid',c.READY,c.READY])]
        base=np.array([-1,-1,1,2])
        a=np.array([4,3,2,1])
        b=schedule(states,base,a,a+1,base)
        np.testing.assert_array_equal(b[c.RECOVER],[4,-1,1,2])
        np.testing.assert_array_equal(b[c.CONTROL],[-1,-1,2,1])
        np.testing.assert_array_equal(b[c.TASK_QUERY],[-1,-1,3,2])

    def test_labels(self):
        p=pairs(c.effects())
        self.assertEqual(len(set(c.ORDERS)),len(c.ORDERS))
        self.assertIn((c.AGENT,c.CONTROL),p)
        self.assertIn((c.AGENT,c.RECOVER),p)
        self.assertIn((c.AGENT,c.ALWAYS),p)
        self.assertIn((c.AGENT,c.REDACT),p)

    def test_delay(self):
        q=np.zeros(5,int)
        g=dict(times=np.array([1,1,2,2,3]),seen=np.ones((5,1),bool),x=np.arange(5).reshape(-1,1,1))
        hit,x=c.read_value(q,g,c.DELAY)
        np.testing.assert_array_equal(hit,[False,False,True,True,True])
        np.testing.assert_array_equal(x[:,0],[0,0,1,1,3])

    def test_no_result(self):
        x=np.array([[[.1,-.1]],[[.1,-.1]],[[0.,0.]],[[.2,-.2]]])
        g=dict(x=x,seen=np.array([[1],[1],[0],[1]],bool))
        p=np.tile([.48,.52],(3,4,1));z=dict(p=p,pred=p.argmax(-1),off=0*p,slope=0*p+1)
        q=np.array([-1,0,0,0])
        y,_=c.prediction(z,q,g,np.zeros((1,2)),c.AGENT)
        np.testing.assert_array_equal(y['p'],p)
        y,_=c.prediction(z,q,g,np.ones((1,2)),c.REDACT)
        np.testing.assert_array_equal(y['p'],p)
        np.testing.assert_array_equal(y['observed'][0],[False,True,False,True])
        y,_=c.prediction(z,q,g,np.zeros((1,2)),c.ALWAYS)
        np.testing.assert_array_equal(y['p'][:,[0,2]],p[:,[0,2]])
        self.assertTrue(np.all(y['p'][:,[1,3],0]>p[:,[1,3],0]))

    def test_no_assets(self):
        g=dict(x=np.zeros((2,0,2)),seen=np.zeros((2,0),bool))
        seen,x=c.read_value(np.array([-1,-1]),g,c.AGENT)
        self.assertFalse(seen.any())
        self.assertFalse(x.any())


if __name__=='__main__':unittest.main()
