import unittest
from unittest.mock import patch
import numpy as np
import value_issueoffers as offers
import value_issuecredit as trade


class UnitCredit(unittest.TestCase):
    def test_request_binding(self):
        c={'a':'first','b':'second','c':'new'}
        m={('t','q','a'):dict(yes=False,hard=False),('t','q','b'):dict(yes=True,hard=False),
            ('t','q','c'):dict(yes=True,hard=True)}
        b=dict(task='t',active=np.ones(3,bool),d=dict(identity=np.array(list(c))),
               contract=np.array([False,False,True]))
        with patch.object(offers,'registry',return_value=({'t':c},)),patch.object(offers,'judgments',return_value=m):
            self.assertEqual(offers.allowed(b,'q',offers.OPEN).tolist(),[True,True,True])
            self.assertEqual(offers.allowed(b,'q',offers.ADMIT).tolist(),[False,True,True])
            self.assertEqual(offers.allowed(b,'q',offers.CONFIRM).tolist(),[False,False,True])
            self.assertEqual(offers.allowed(b,'q',offers.ORIGINAL).tolist(),[False,True,False])

    def test_cannot_choose_a_different_instrument_if_requested_asset_missing(self):
        b=dict(ptr=np.array([0,2,3,4]),ix=np.arange(3),active=np.array([True,True,True,False]))
        score=np.array([1.,2.,4.,4.])
        x=offers.select(b,score,np.array([True,False,False,False]))
        np.testing.assert_array_equal(x,[0,-1,-1])
        with self.assertRaises(AssertionError):offers.select(b,score,np.ones(len(score),bool))

    def test_repartitioning_duplicate_content_does_not_change_embedding(self):
        w=offers.maxpool(np.array([[1.,2.],[3.,4.]]),np.array([1,1]))
        q=offers.maxpool(np.array([[1.,2.],[3.,4.],[3.,4.]]),np.array([1,.1,.9]))
        np.testing.assert_allclose(w,q)

    def test_offer_requires_correct_forecast_and_publisher(self):
        b=dict(active=np.array([True,True]),pos=np.array([0,2]),
             d=dict(identity=np.array(['a','b']),current=np.array([[1.,-.4],[-.3,.2]])))
        scales={'current':{'a':[.8,0.],'b':[.1,.3]}}
        x,y=trade.offer(b,'current',np.array([0,-1,1]),scales)
        np.testing.assert_array_equal(x[1],0.)
        np.testing.assert_array_equal(y,[[.8,0.],[0.,0.],[.1,.3]])
        with self.assertRaises(AssertionError):trade.offer(b,'current',np.array([0,1,-1]),scales)

    def test_hold_action_and_empty_result_preserve_original(self):
        p=np.array([[[.51,.49],[.47,.53]]]*3)
        z=dict(p=p,off=np.zeros_like(p),slope=np.ones_like(p))
        a,b=trade.reconcile(z,np.arange(2),np.array([[-.5,.5],[0.,0.]]),np.array([[0.,1.],[1.,1.]]))
        np.testing.assert_array_equal(a,p)
        np.testing.assert_array_equal(b,p.argmax(-1))

    def test_first_policy_no_active_returns(self):
        sample=dict(brier=np.zeros(30),net=np.zeros(30),active=np.zeros(30,bool),seen=np.ones(30,bool))
        q=trade.quote(sample,np.ones(30,bool))
        self.assertEqual(q['price'],0.)
        self.assertEqual(q['hits'],30)
        self.assertEqual(q['changes'],0)


if __name__=='__main__':unittest.main()
