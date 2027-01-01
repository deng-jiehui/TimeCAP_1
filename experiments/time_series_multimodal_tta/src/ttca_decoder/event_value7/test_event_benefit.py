import unittest
from unittest.mock import patch
import numpy as np

from value_inspection import assess
import value_conditions as module


class TestBenefit(unittest.TestCase):
    def test_neutral_on_ignored_label(self):
        p=np.array([[.25,.5,.25],[.3,.25,.45]])
        z=dict(off=np.zeros((1,*p.shape)),slope=np.ones((1,*p.shape)))
        a=list(module.partitions(3)).index(((0,),(2,)))
        q=module.move(p[:,None],a,np.array([[1.,0.],[0.,0.]]))
        r=assess(z,q,a,p,np.array([1,2]),np.array([[True,False],[False,False]]))
        np.testing.assert_equal(r['n'],[1,0])
        np.testing.assert_equal(r['active'],[1,0])
        np.testing.assert_allclose(r['likelihood'],0.)
        self.assertLess(r['brier'][0],0.)

    def test_alternative_dates_are_held(self):
        features=np.array([0,1,2]);price=np.array([1,1,4])
        assigned=dict(j=np.array([0,-1,2,0]),axis=np.array([0,-1,1,0]))
        score=np.array([[.1,.4],[.8,.5],[2.,0.]])
        with patch.object(module,'availability',return_value=(features,price)), \
             patch.object(module,'grade',return_value=score):
            for kind in ('publisher','price'):
                q=module.anchor('t','cal',assigned,'learned','unused','routine',kind)
                np.testing.assert_equal(q['axis'],assigned['axis'])
                np.testing.assert_equal(q['apply'],[1,0,0,1])
                np.testing.assert_equal(q['j'],[0,-1,2,0] if kind=='publisher'else [1,-1,2,1])
                np.testing.assert_equal(price[q['j']],price[assigned['j']])

    def test_no_signal(self):
        p=np.array([[[.9,.1],[.1,.9]]])
        z=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p))
        with patch.object(module,'base',return_value=z):
            order=dict(j=np.array([-1,-1]),axis=np.array([-1,-1]))
            r=module.apply('t','cal',order)
            np.testing.assert_equal(r['p'],p)
            np.testing.assert_equal(r['asked'],False)


if __name__=='__main__':unittest.main()
