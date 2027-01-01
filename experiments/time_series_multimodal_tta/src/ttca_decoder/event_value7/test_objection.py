"""Use analytic fixtures only, including additive and non-additive pieces of evidence."""
import unittest
from unittest.mock import patch
from value_publisher import address,embargo,UTC
from value_objection import options,scale,CAP,revise,np
from value_economy import timestamp
from value_register import series


class Challenge(unittest.TestCase):
    def test_swap(self):
        both=np.array([[[.1,.2,.7],[.1,.7,.2]],[[.3,.4,.3],[.2,.7,.1]]])
        x=options(both)
        self.assertAlmostEqual(x['joint'],.5)
        self.assertAlmostEqual(x['observation'],.55)
        self.assertAlmostEqual(x['joint_novel'],.4)
        y=options(both[::-1])
        for k,v in x.items():self.assertAlmostEqual(v,y[k])
        both[0,1,:]=[.7,.1,.2]
        self.assertEqual(options(both)['joint'],0.)
        self.assertEqual(options(both)['joint_novel'],0.)
        self.assertEqual(options(both)['support'],0.)

    def test_joint_margin(self):
        p=np.array([[[.1,.7,.2],[0.,.7,.3],[.1,.7,.2]]])
        choice=np.array([[1,0],[0,1],[2,1]])
        adjusted,delta=scale(p,choice,np.array([9.,1.,0.]))
        np.testing.assert_allclose(delta,[[CAP,0.,0.]])
        np.testing.assert_array_equal(adjusted[:,1:],p[:,1:])
        np.testing.assert_array_equal(p[:,0,2],adjusted[:,0,2])
        self.assertAlmostEqual(adjusted[0,0,0]/adjusted[0,0,1],3./7.)
        x,dx=scale(p,choice[:,::-1],np.array([-9.,-1.,0.]))
        np.testing.assert_allclose(x,adjusted)
        np.testing.assert_allclose(delta,dx)

    def test_no_observation(self):
        z=dict(p=np.array([[[.6,.4],[.3,.7],[.6,.4]]]),pred=np.array([[0,1,0]]),
               off=0.,slope=1.,status=np.array([['ok'],['stop'],['ok']]),
               wording=np.array([['word'],['x'],['query']]),doc=np.array([[''],['doc'],['doc']]))
        m=revise(z,[0],np.array([[0,1],[1,0],[0,1]]),np.ones((3,1)),0,1.)
        np.testing.assert_array_equal(m['observed'],[[False,False,True]])
        np.testing.assert_array_equal(m['p'][:,:2],z['p'][:,:2])
        np.testing.assert_array_equal(m['asked'],[[True,False,True]])
        self.assertGreater(m['p'][0,2,1],.4)

    def test_motion_requires_pair(self):
        src=dict(times=np.array([[0,1400]]),terms=np.array(['current','advection']),
                 values=np.array([[[0.,0.],[.3,np.nan]]]))
        with patch('value_register.get',return_value=src):
            self.assertEqual(list(series(dict(task='other',i=0,cut=2000),'region')),[])

    def test_press(self):
        s='EMBARGOED UNTIL RELEASE AT 10:00 A.M. EST, FRIDAY, DECEMBER 20, 2019 BEA 19-70'
        self.assertEqual(embargo(s).hour,15)
        with self.assertRaises(ValueError):embargo(s.replace('EST','EDT'))
        with self.assertRaises(ValueError):embargo(s.replace('FRIDAY','MONDAY'))
        self.assertEqual(timestamp("D:20191220100000-05'00'"),embargo(s))
        title='Gross Domestic Product (Second Estimate), First Quarter 2021, BEA 21-22'
        self.assertTrue(address(dict(title=title,date='2021-05-27')).endswith('/2021-05/gdp1q21_2nd.pdf'))
        with self.assertRaises(ValueError):address(dict(title=title.split(',')[0],date='2021-05-27'))


if __name__=='__main__':unittest.main()
