"""Clock quality gates can only use pre-decision price records."""
import unittest
from unittest.mock import patch
from value_cashclock import np,OFFSETS,pass_,unique_rows
from value_cashsource import reference
from value_cashreceipt import added
import value_cashreceipt


class Audit(unittest.TestCase):
    def test_different_day(self):
        with self.assertRaises(AssertionError):
            reference(b'observation_date,SP500\n2020-02-01,50.0\n')

    def test_missing_season(self):
        ref=dict(matched=244,p95_bp=1.)
        rows=[dict(summer=d,offset=o,rho=.9 if o==0 else .3)for o in OFFSETS for d in (False,True)]
        self.assertTrue(pass_(ref,rows))
        self.assertFalse(pass_(ref|dict(p95_bp=40.),rows))
        self.assertFalse(pass_(ref|dict(matched=12),rows))
        altered=[x|dict(rho=.98)if x['summer']and x['offset']==60 else x for x in rows]
        self.assertFalse(pass_(ref,altered))
        with self.assertRaises(AssertionError):pass_(ref,rows[:-1])

    def test_duplicate(self):
        t=np.array([1,2,2,3])
        bars=np.array([[1.,2.,.5,1.],[1.,2.,1.,1.],[1.,2.,1.,1.],[1.,.75,.5,1.]])
        checks=unique_rows(t,bars)
        np.testing.assert_array_equal(checks['repeated'],[1,0,0,1])
        np.testing.assert_array_equal(checks['bad_bar'],[1,1,1,0])

    def test_only_if_available(self):
        with patch.object(value_cashreceipt,'cash',return_value=dict(times=np.array([10,15,20]))):
            self.assertEqual(list(added(dict(times=np.array([2,7,21])),0)),[])
