import unittest
import numpy as np
from value_arrival import bounds
from value_askwhen import relation,pieces
from value_anticipate import center,estimate
from value_warrant import decode,evaluate
from value_authorize import invoice


class VerifiedTiming(unittest.TestCase):
    def test_validity(self):
        self.assertEqual(bounds('nominal',10,30,1),(10,30))
        self.assertEqual(bounds('from_now',10,30,1),(1,21))
        with self.assertRaises(AssertionError):bounds('from_now',10,30,11)
        with self.assertRaises(ValueError):bounds('after',10,30,0)
        for x in (12,24):
            idx=np.arange(x)
            np.testing.assert_array_equal(np.r_[tuple(idx[v]for k,v in pieces(x).items()if k!='all')],idx)

    def test_claim(self):
        d=dict(x=dict(unit=np.array([[1.,3.,10.],[np.nan]*3])),inside=np.ones((2,3),bool))
        status,x=evaluate(d,'last(unit) > 6.26')
        self.assertEqual(status,'comparison')
        np.testing.assert_allclose(x,[1.,np.nan])
        np.testing.assert_allclose(evaluate(d,'mean(middle_unit)')[1],[3.,np.nan])
        for invalid in ['last(unavailable) > 6','last(unit) or (unit)','max(unit) <> 13','unit > 0',
                        'last(unit) > 0 and last(unit) < 2','sum(unit) > 10000','STOP']:
            self.assertIsNone(evaluate(d,invalid)[1])
        self.assertEqual(decode('station | field'),('search','station field'))
        self.assertEqual(decode('station | field | other')[0],'invalid')
        self.assertEqual(decode('first | <data>')[0],'invalid')

    def test_profile(self):
        y=np.arange(100)
        self.assertAlmostEqual(relation(y,2*y),1.)
        self.assertEqual(relation(y[:15],y[:15]),0.)
        train=np.arange(5.)[:,None]*0+1.
        test=np.array([[1.],[1.]])
        x=np.array([1.,2.,3.,-1.,5.,2.,7.])[:,None]
        m=x>0
        got=center(x,train,test,m)
        self.assertEqual(got[3,0],0.)
        self.assertEqual(got[5,0],-.75)
        # No future test value is used to fit the forecast of a measurement.
        self.assertEqual(got[5,0],center(x[:6],train,test[:1],m[:6])[5,0])

    def test_consent(self):
        p=np.array([[[.6,.4],[.3,.7],[.6,.4],[.65,.35]]])
        z=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p))
        d=dict(index=np.zeros(4,int),asked=np.ones(4,bool),
          approved=np.array([True,False,True,True]),available=np.array([True,True,False,True]),
          effect=np.broadcast_to(np.array([-1.,1.]),(4,2)))
        out=invoice(z,d,np.ones(4,bool),np.array([True,True,True,False]))
        np.testing.assert_array_equal(out['p'][:,1:],p[:,1:])
        self.assertEqual(out['pred'][0,0],1)
        np.testing.assert_array_equal(out['observed'],[[True,True,False,True]])
        no=invoice(z,d,np.zeros(4,bool))
        np.testing.assert_array_equal(no['p'],p)
        self.assertTrue((no['request']<0).all())
