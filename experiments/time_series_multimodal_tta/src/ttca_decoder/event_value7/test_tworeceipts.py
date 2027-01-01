"""Check call accounting and distinguish overlap of releases from overlap of dates."""
import unittest
from value_tworeceipts import np,bound,combination,DIRECT,TYPE,PROPOSITION,RAW,SHAM,PEER,equivalent


class Crossed(unittest.TestCase):
    def test_proof(self):
        a=np.array(['same','same','','key','same',''])
        b=np.array(['same','other','','','same','key'])
        mask=np.array([1,1,1,1,0,1],bool)
        np.testing.assert_array_equal(bound(a,b,mask),[True,False,False,False,False,False])

    def test_charge_all(self):
        q=np.array([1,1,0,0],bool)
        r=np.array([1,0,1,0],bool)
        news=np.array([1,0,0,0])
        posts=np.array([0,7,0,0])
        first=dict(call=q,news=news,posts=posts)
        hit=np.array([1,0,0,0],bool)
        bill=combination(np.array([2,1,0,0]),first,r,hit,hit)
        self.assertEqual(bill['calls'],7)
        self.assertEqual(bill['second_miss'],1)
        self.assertEqual(bill['repeat'],1)
        self.assertEqual(bill['both'],1)
        self.assertEqual(bill['first_posts'],7)
        self.assertEqual(bill['total_reports'],2)
        self.assertEqual(bill['skipped'],1)

    def test_specific_controls(self):
        self.assertEqual(equivalent(TYPE,SHAM),'misled_same')
        self.assertEqual(equivalent(TYPE,RAW),'question_same')
        self.assertEqual(equivalent(DIRECT,RAW),'raw_same')
        self.assertEqual(equivalent(PROPOSITION,PEER),PEER)
