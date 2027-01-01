"""Temporal tests independent of all scored records."""
import unittest
from unittest.mock import patch
from value_validity import (np,DAY,match,features,between)
from value_windowreader import threshold,MAXIMUM,growing
from value_windowpolicy import order
from value_windowtest import assigned


class Temporal(unittest.TestCase):
    def test_validity(self):
        x=np.array([0,DAY,3*DAY])
        y=match(x,x+DAY,np.array([-1,0,DAY,DAY,2*DAY,3*DAY,4*DAY]))
        np.testing.assert_array_equal(y,[-1,0,1,1,-1,2,-1])

    def test_current_only(self):
        x=np.arange(16,dtype=float).reshape(2,4,2)
        y=features(x,True)
        self.assertTrue(np.isnan(y[0,0,2:4]).all())
        self.assertTrue(np.isnan(y[1,-1,4:6]).all())
        x[1]+=1.e3
        np.testing.assert_array_equal(y[0],features(x,True)[0])
        np.testing.assert_array_equal(features(x,False)[0],features(x[:1],False)[0])

    def test_expanding(self):
        t=np.arange(175)
        z=dict(ix=t,times=t,end=t+12)
        for fn in (between,growing):
            for past,later in fn(z):
                self.assertLess(max(t[past])+12,min(t[later]))
                self.assertEqual(max(past)+13,min(later))

    def test_prevalue(self):
        np.testing.assert_array_equal(order(np.array([[0.,0.,0.],[1.,0.,2.]])),[-1,2])
        np.testing.assert_array_equal(order(np.array([[-np.inf,-np.inf]]),True),[-1])
        x=np.array([[.0,.0],[2.,-2.]])
        np.testing.assert_allclose(threshold(x),[[0.,0.],[MAXIMUM,-MAXIMUM]])

    def test_denies_gap(self):
        x=np.arange(4)
        z=dict(ix=x,times=x,start=x+[0,0,DAY,0],ids=['a','b','c','d'])
        docs=[dict(axis='prospective'),dict(axis='interval')]
        with patch('value_windowtest.informative',return_value={'t'}),patch(
            'value_windowtest.issues',return_value=docs),patch('value_windowpolicy.issues',return_value=docs):
            np.testing.assert_array_equal(assigned('t',z),[0,0,-1,0])
