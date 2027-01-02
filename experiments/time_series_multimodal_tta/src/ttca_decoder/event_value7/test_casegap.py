import unittest
from value_casegap import (np,pair,restrict,book_at,fraction_,price_,MODES,SAME,POLICY,CONTROLLED,
    POSITION,SIGNAL,BASE,ALL,LIMIT,reserve)


def example():
    old=dict(times=np.array([1,2]),start=np.array([2,2]),end=np.array([3,4]))
    q=dict(ids=np.array([3]),times=np.array([6]),start=np.array([6]),p=np.array([[[.4,.6]]]))
    offer=np.ones((1,len(BASE)))
    on=np.ones(1,bool)
    h=reserve(on,on,on,offer,offer,np.ones(2))|dict(ids=q['ids'],times=q['times'])
    return old,q,h


class Lead(unittest.TestCase):
    def test_order(self):
        x,q,_=example()
        np.testing.assert_equal(pair(x,q),[False,True])
        x['end'][0]=6
        with self.assertRaises(AssertionError):pair(x,q)

    def test_copy_original(self):
        x,q,h=example()
        x['start']=x['times']
        d,a=book_at(x,dict(y=np.arange(2)),q,dict(p=np.zeros((2,2)),end=x['end']),h)
        self.assertTrue(a.all())
        for key in MODES:
            np.testing.assert_array_equal(h[POSITION],d[key][POSITION])

    def test_early_selection(self):
        x,q,h=example()
        p=np.array([[.4,.6],[.2,.8]])
        r,e=restrict(dict(p=p),dict(p=p[None],y=np.arange(2)),pair(x,q))
        np.testing.assert_equal(e['y'],[1])
        np.testing.assert_equal(e['p'][0],r['p'])
        blank=dict(p=np.empty((0,2)))
        a=fraction_(blank)
        bids,tie=price_(blank,{},p,a)
        self.assertFalse(a.any()or bids.any()or tie.any())


if __name__=='__main__':unittest.main()
