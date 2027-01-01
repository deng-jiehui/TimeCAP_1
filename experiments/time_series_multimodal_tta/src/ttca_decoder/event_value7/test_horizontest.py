import unittest
from unittest.mock import patch

import numpy as np
import value_revisionclock as horizons
import value_horizontest as replay


class LeadAudit(unittest.TestCase):
    def test_grouped_days(self):
        a=np.array([0,1,0,2,1,0])
        rows=horizons.leadership(a)
        self.assertEqual([r[0]for r in rows],[0,1,2])
        np.testing.assert_array_equal(sum(x[1]for x in rows),np.ones_like(a))

    def test_lead_only_known_clocks(self):
        b=dict(ix=np.arange(2),clocks=np.array([1,2]))
        self.assertEqual(horizons.lag(dict(start=np.array([1,4])),b).tolist(),[0,2])
        with self.assertRaises(AssertionError):horizons.lag(dict(start=np.array([1,1])),b)

    def test_day_weighted_auc(self):
        y=np.array([0,0,0,1,0])
        p=np.array([[.4,.6],[.4,.6],[.4,.6],[.5,.5],[.9,.1]])
        r=list(horizons.diagnose(y,p,np.stack([p,p],1),1,np.array([1,1,1,2,3])))
        self.assertEqual(r[0]['days'],3)
        self.assertAlmostEqual(r[0]['row_auc'],.25)
        self.assertAlmostEqual(r[0]['day_auc'],.5)
        self.assertAlmostEqual(r[-1]['day_auc'],.5)

    def test_no_supported_two_class_statistic(self):
        self.assertIsNone(horizons.roc(np.ones(3),np.ones(3),np.ones(3)))

    def test_eligibility_without_changing_original_data(self):
        ix=np.arange(3)
        a=dict(ix=ix,clocks=ix,group=np.array(['a','a','a']),pos=ix)
        z=dict(start=np.array([0,2,2]))
        with patch.object(replay,'state',return_value=z),patch.object(replay,'library',return_value=a):
            b=replay.dated('t','fit','reference')
            self.assertTrue(replay.sensitive('t'))
        self.assertEqual(b['group'][0],b['group'][2])
        self.assertNotEqual(b['group'][0],b['group'][1])
        self.assertEqual(a['group'].tolist(),['a','a','a'])

    def test_same_lead_does_not_refit_identical_predictions(self):
        ix=np.arange(3)
        a=dict(ix=ix,clocks=ix,group=np.array(['a','b','a']),pos=ix)
        with patch.object(replay,'state',return_value=dict(start=ix)),patch.object(replay,'library',return_value=a):
            self.assertFalse(replay.sensitive('t'))

    def test_truly_out_of_support_lead(self):
        ix=np.arange(3)
        a=dict(ix=ix,clocks=ix,group=np.array(['a','b','a']),pos=ix)
        def state(t,s):return dict(start=ix+int(s=='cal'))
        with patch.object(replay,'state',side_effect=state),patch.object(replay,'library',return_value=a):
            self.assertFalse(replay.sensitive('t'))
            self.assertTrue(replay.sensitive('t','cal'))


if __name__=='__main__':unittest.main()
