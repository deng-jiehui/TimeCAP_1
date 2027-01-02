import unittest
from value_clueplans import (np,choose,payment,BASE,LIMIT,POSITION,POLICY,CONTROLLED,reserve,BEST)


class Schedule(unittest.TestCase):
    def test_zero_price(self):
        ask=np.array([True,False,True])
        can=np.array([True,True,True])
        buy=np.array([True,False,False])
        scores=np.zeros((3,len(BASE)))
        spare=scores.copy()
        spare[:,2]=.4
        spare[:,1+LIMIT]=.2
        h=reserve(ask,buy,can,scores,spare,np.zeros(2))
        self.assertFalse(h[POLICY].any()or h['auto_pays'].any())
        np.testing.assert_equal(h[BEST],[1,1,1])
        np.testing.assert_equal(h[POSITION],[LIMIT,1,1])

    def test_no_purchase_without_valid_request(self):
        scores=np.ones((3,len(BASE)))
        ask=np.array([True,False,False])
        any_=np.array([True,True,False])
        w=reserve(ask,ask,any_,scores,scores,np.ones(2))
        np.testing.assert_equal(w[POLICY],ask)
        np.testing.assert_equal(w[POSITION]>=LIMIT,ask)
        np.testing.assert_equal(w['auto_pays'],any_)
        with self.assertRaises(AssertionError):
            reserve(ask,any_,any_,scores,scores,np.ones(2))

    def test_no_overlap(self):
        with self.assertRaises(AssertionError):
            payment(dict(end=np.array([4,6])),None,np.array([6]),{})

    def test_fit_then_price(self):
        m=len(BASE)
        p=np.array([[.5,.5]])
        z=dict(p=p[None],pred=np.zeros((1,1),int),off=p[None]*0,slope=p[None]*0+1,y=np.array([1]))
        a=np.ones((1,m))
        x=dict(p=p,end=np.array([1]),sign=a,numerator=a,denominator=a,
               shift=np.tile([-.2,.2],(1,m,1)),key=np.full(a.shape,'1'),active=a>0)
        v,b,r=payment(x,p,np.array([2]),z)
        self.assertFalse(r.any()or v.any()or b.any())


if __name__=='__main__':unittest.main()
