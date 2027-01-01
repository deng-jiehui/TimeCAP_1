"""Query-scoped blind verification. Paid and unused items remain in the log."""
import unittest
import numpy as np
from value_bearing import ORDERS,unpack,quote
from value_bearingcheck import changed,support


class Verification(unittest.TestCase):
    def test_evidence_order_restored(self):
        raw=np.array([[.8,.15,.05],[.88,.02,.1],[.75,.1,.15]])
        rotated=np.asarray([row[list(seq)]for row,seq in zip(raw,ORDERS)])
        np.testing.assert_array_equal(unpack(rotated),raw)
        self.assertEqual(support(unpack(rotated)),(True,True,True,'direct'))

    def test_not_decided_by_fixed_letter(self):
        held=np.tile([.85,.1,.05],(3,1))
        self.assertEqual(support(unpack(held)),(False,False,True,'disagreement'))

    def test_absent_and_ties_cannot_pass_unanimous_test(self):
        self.assertEqual(support(None),(False,False,False,'unverified'))
        self.assertEqual(support(np.full((3,3),1./3)),(False,False,False,'tie'))
        self.assertEqual(support(np.eye(3)[[0,1,0]]),(False,True,True,'topic_agreed'))

    def test_cited_phrase_uses_source_order(self):
        b='cloudy | winds and rain | sunny | rain and wind and wind'
        self.assertEqual(quote(b,['rain','wind']),'winds and rain | rain and wind and wind')
        self.assertEqual(quote(b,['rain','wind'],8),'rain and')
        self.assertEqual(quote(b,['mystery'],6),'cloudy')

    def test_failsafe_retains_charge_even_when_everything_is_rejected(self):
        p=np.tile([.125,.875],(3,4,1))
        prior=dict(p=p,pred=p.argmax(2))
        proposal=dict(p=p[:,:,::-1],pred=1-prior['pred'],request=np.ones((3,4)),step=np.full((3,4),.75))
        out=changed(proposal,prior,np.array([True,False,True,False]))
        np.testing.assert_array_equal(out['p'][:,1::2],prior['p'][:,1::2])
        np.testing.assert_array_equal(out['pred'][:,::2],proposal['pred'][:,::2])
        np.testing.assert_array_equal(out['request'],proposal['request'])
        self.assertTrue(np.all(out['step'][:,1::2]==0))


if __name__=='__main__':unittest.main()
