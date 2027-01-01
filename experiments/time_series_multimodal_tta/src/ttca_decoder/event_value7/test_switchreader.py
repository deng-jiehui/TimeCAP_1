import unittest
from unittest.mock import patch
from value_switchreader import (np,transfer,foreground,DESK,CROWD,check)


class TestSwitchReader(unittest.TestCase):
    def test_ternary_focus_and_silence(self):
        p=np.array([[.1,.8,.1,0.],[.1,.8,.1,0.],[.1,.3,.2,.4],[0.,.5,0.,.5]])
        np.testing.assert_allclose(foreground(p,np.array([0,-1,0,1])),[-.35,.7,np.nan,np.nan],
                                    atol=1.e-10,equal_nan=True)
        with self.assertRaises(AssertionError):foreground(p,np.array([3,0,1,1]))

    def test_binary_reversed_focus(self):
        p=np.array([[.15,.75,.1],[.15,.75,.1]])
        np.testing.assert_allclose(foreground(p,np.array([1,0])),[.6,-.6])

    def test_receiving_column(self):
        u=dict(keys=[dict(channel=CROWD),dict(channel=CROWD)])
        views=np.array([[.7,.3],[.2,-.4],[.2,-.2]])
        a=dict(request=np.array([[1,-1,0]]),observed=np.array([[True,False,False]]))
        b=a|dict(request=np.array([[0,-1,1]]))
        x,c,zero=transfer(u,a,b,views)
        self.assertEqual((c,zero),(1,0))
        self.assertEqual(x[0,0],.3)
        self.assertEqual(np.isfinite(x).sum(),1)
        with self.assertRaises(AssertionError):
            transfer(u,a,b|dict(observed=np.array([[True,True,False]])),views)

    @patch('value_switchreader.press',return_value={'time':np.array([7])})
    @patch('value_switchreader.reading',side_effect=lambda j,k:k['value'])
    def test_no_support_and_cutoff(self,*_):
        u=dict(keys=[dict(channel=DESK,value=2.),dict(channel=DESK,value=0.)],
             archive=dict(id=np.array([[0,0]])),z=dict(times=np.array([12])))
        a=dict(request=np.array([[0]]),observed=np.array([[True]]))
        b=a|dict(request=np.array([[1]]))
        v=np.array([[2.,3.]])
        x,c,z=transfer(u,a,b,v)
        self.assertEqual((c,z),(1,1))
        self.assertFalse(np.isfinite(x).any())
        self.assertEqual(transfer(u,a,b,v,False)[0][0,1],0.)
        u['z']['times'][0]=7
        with self.assertRaises(AssertionError):transfer(u,a,b,v)

    def test_diagonal_requires_probability_and_receipt(self):
        x={k:np.array([0])for k in ('pred','asked','observed','request','p','step')}
        check(x,x)
        for k in x:
            with self.assertRaises(AssertionError):check(x,x|{k:np.array([1])})
