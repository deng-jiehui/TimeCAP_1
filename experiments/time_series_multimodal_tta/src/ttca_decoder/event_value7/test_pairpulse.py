import unittest
from unittest.mock import patch

import numpy as np
import value_releasedpairs as book
import value_pairpulse as impact


class Pulse(unittest.TestCase):
    def test_strict_interval(self):
        a=np.array([0,0,1,0],int)
        self.assertEqual(book.local_label(a,0.,.5,1),0)
        self.assertEqual(book.local_label(a,.5,.75,1),1)
        self.assertEqual(book.local_label(a,.1,.2,1),-1)
        self.assertEqual(book.local_label(np.array([2]),0.,1.,2),2)

    def test_labels_only_describe_visible_change(self):
        before=dict(family='a',submitted=20,accepted=10,heading='Desk')
        after=before|dict(submitted=14,accepted=10)
        self.assertEqual(book.describe(before,after),'Desk Amount submitted decreased. Amount accepted unchanged.')
        with self.assertRaises(AssertionError):book.describe(before,after|dict(family='b'))

    def test_same_day_one_vote(self):
        d=np.array([1,2,2,2,4,4])
        w,n=impact.balanced(d)
        self.assertEqual(n,3)
        np.testing.assert_allclose(np.bincount(d,w)[[1,2,4]],1.)

    def test_no_information_no_change(self):
        n=impact.ENOUGH+12
        c=np.column_stack([np.ones(n),np.arange(n)%2])
        x=np.ones((n,2))
        p=np.ones((n,2))/2.
        y=np.arange(n)%2
        self.assertIsNone(impact.fit(c,x,p,y,np.arange(n)))
        self.assertIsNone(impact.fit(c,c,p,y,np.zeros(n,int)))
        np.testing.assert_array_equal(impact.response(None,c,x,2),0.)

    def test_bounds_and_duplicated_dates(self):
        n=max(60,impact.ENOUGH)
        z=np.arange(n)
        x=(z%2).astype(float)[:,None]
        y=x[:,0].astype(int)
        p=np.ones((n,2))/2
        c=np.ones((n,1))
        mod=impact.fit(c,x,p,y,z)
        pred=impact.response(mod,c,100*x,2)
        self.assertLessEqual(abs(pred).max(),impact.MAXIMUM+1.e-10)
        self.assertGreater(pred[1,1],0.)
        np.testing.assert_allclose(pred.sum(1),0.,atol=1.e-12)
        d=np.repeat(z,1+z%3)
        other=impact.fit(c[d],x[d],p[d],y[d],z[d])
        np.testing.assert_allclose(impact.response(other,c,100*x,2),pred,atol=1.e-10)

    def test_endpoint_agreement_only(self):
        a=np.array([[1.,-1.],[-1.,1.],[.3,-.3],[0.,0.]])
        b=np.array([[.2,-.2],[.4,-.4],[1.,-1.],[1.,-1.]])
        np.testing.assert_allclose(impact.agree(a,b),[b[0],[0.,0.],a[2],[0.,0.]])

    def test_no_edit_no_revision(self):
        a=dict(p=np.full((2,2),.5),pos=np.arange(2),group=np.array(['a','a']),
            obs=np.array([[[0.,.1],[0.,.1]],[[0.,.2],[.1,.4]]]),age=np.ones(2),old=np.zeros(2),
            time=np.ones(2),stop=np.ones(2),start=np.zeros(2),changed=np.array([True,False]))
        c,x,ok=impact.sketch(impact.compose(a),impact.EDIT)
        self.assertFalse(ok.any())

    def test_batch_never_splits_shared_clock(self):
        d={'clocks':np.array([100,110,110,110,120])}
        with patch.object(impact,'UNIT',2):
            x=list(impact.timeblocks(d,impact.TRAIN))
        self.assertEqual([t.tolist()for t in x],[[0,1,2,3],[4]])

    def test_no_future_outcomes_in_batch(self):
        n=max(60,impact.ENOUGH+10);r=np.arange(n);p=np.full((n,2),.5)
        a=dict(p=p,pos=r,ix=r,ptr=np.arange(n+1),slots=r,ids=r,group=np.full(n,'a'),style=np.full(n,'x'),
            age=np.ones(n),old=r,time=r+1,clocks=10+r,ends=11+r,start=np.zeros(n),
            stop=np.ones(n),changed=np.ones(n,bool),local=r%2,y=r%2,
            obs=np.stack([np.zeros((n,1)),(r%2)[:,None]],axis=1))
        with patch.object(impact,'library',return_value=a),patch.object(impact,'informative',return_value={'u'}):
            first=impact.ledger('u',impact.EARLY,impact.NOW)
            a['y']=np.where(a['ends']>=a['clocks'][-1],1-r%2,r%2);a['local']=a['y']
            second=impact.ledger('u',impact.EARLY,impact.NOW)
        for k in impact.READERS:np.testing.assert_array_equal(first[k],second[k])
        self.assertTrue((first['history']<a['clocks']).all())


if __name__=='__main__':unittest.main()
