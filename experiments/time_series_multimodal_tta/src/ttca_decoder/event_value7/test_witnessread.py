"""No reinterpretation of a missing alternative as a measured disagreement."""
import unittest
from unittest.mock import patch
import numpy as np
import value_witnessread as u
import value_witnessrevise as v


class Ask(unittest.TestCase):
    def test_free_topic(self):
        self.assertEqual(v.pair('   STOP. ')[0],'stop')
        self.assertEqual(v.pair('very similar | very SIMILAR')[0],'invalid')
        self.assertEqual(v.pair('fragile query | a competitor | indeterminate')[0],'invalid')
        self.assertEqual(v.pair('line goes up | line goes down'),('ok','line goes up','line goes down'))
        self.assertEqual(v.pair('a fragile query')[0],'invalid')
        self.assertIsNone(v.read_order(dict(collapsed=True)))

    def test_order(self):
        d=dict(collapsed=False,which=[2,5,3],i=1,j=0)
        r=v.read_order(d)
        self.assertEqual(r,((2,5,3),1,0))
        self.assertEqual(v.canonical(r),((2,3,5),0,1))
        with self.assertRaises(AssertionError):v.program([1,1],2,0)
        with self.assertRaises(AssertionError):v.program([2],1,-1)
        for version in v.LEVELS:
            q=v.ordered(list(range(5)),version)
            self.assertEqual(sorted(q),list(range(5)))
            self.assertEqual(q[0]!=0,version==v.MOVED)

    def test_feedback(self):
        d=dict(aux_count=20,eligible=8,aux_rate=.02,brier=-.25,net=3.)
        self.assertEqual(v.summary(d,v.HIDDEN),'[withheld]')
        self.assertEqual(v.summary(d,v.PAID),'[+20.00 -0.250 +3.0]')
        self.assertEqual(v.summary(d|dict(eligible=0),v.PAID),'[withheld]')

    def test_delivery(self):
        time=np.array([100,200,300]);ix=np.arange(3)
        q=np.array([[[.1,.3],[.6,.5],[.8,np.nan]],[[.2,.8],[.5,.5],[.3,.2]],
            [[.6,.1],[np.nan,np.nan],[np.nan,np.nan]]])
        when=np.array([[98,81,99],[196,199,197],[290,0,0]])
        future=dict(time=time,when=when,bill=np.where(when>0,2,0),consequences=['left','right'])
        forecast={k:q for k in u.AXES}|dict(through=np.array([72,165,217]))
        menu=[v.program([2,0,1],0,1),v.program([1],1,1)]
        def clock(t,ix,h,rule):return np.array([-1,1,-1])if rule==u.DECLARED else np.array([0,1,-1])
        with patch.object(u,'catalog',return_value=future),patch.object(u,'model',return_value=forecast), \
             patch.object(u,'calendar',return_value='timed'),patch.object(u,'scope',return_value=ix), \
             patch.object(u,'aligned',side_effect=clock),patch.object(u,'data',return_value=dict(times=time)):
            d=u.collect('test',menu,ix)
            np.testing.assert_equal(d['records'][:,0],[3,3,0])
            np.testing.assert_equal(d['count'][:,0],[2,3,0])
            np.testing.assert_equal(d['charge'][:,0],[6,6,0])
            np.testing.assert_allclose(d[u.TRAINED][:,0],[-.05,-.5/3,np.nan])
            np.testing.assert_allclose(d[u.SINGLE][:,0],[.35,1./3,np.nan])
            np.testing.assert_allclose(d[u.RIVAL][:,0],[.4,.5,np.nan])
            np.testing.assert_allclose(d[u.SOLO][:,0],[np.nan,.1,np.nan])
            np.testing.assert_allclose(d[u.CLOCKS][:,0],[np.nan,-.5/3,np.nan])
            np.testing.assert_allclose(d[u.TRAINED][:,1],[.5,.5,np.nan])
            future['when'][0,0]=100
            with self.assertRaises(AssertionError):u.collect('test',menu,ix)


if __name__=='__main__':unittest.main()
