"""Literal endpoint claims and scope checks for new agent-supplied topics."""
import unittest
import numpy as np
from value_topicviews import numeric_query,clean_terms,panel,zeros,PHRASE


class TopicTests(unittest.TestCase):
    def test_instrument(self):
        self.assertIsNone(numeric_query('Nikkei 225 30 minute returns'))
        self.assertIsNone(numeric_query('SPY option flow'))
        self.assertIsNone(numeric_query('SPY 5min volume relative to QQQ'))
        self.assertIsNone(numeric_query('SPY 5m versus 30m volatility'))
        self.assertIsNone(numeric_query('SPY 17 minute volatility'))
        self.assertEqual(numeric_query('SPY 5m vol range'),('SPY/5','realized variation'))
        self.assertEqual(numeric_query('SPY volume percentile'),(PHRASE+'/0','volume percentile'))
        self.assertEqual(numeric_query('SPY 5min volume exhaustion'),(PHRASE+'/5','volume versus average'))
        self.assertEqual(numeric_query('SPY 5 minute volume'),(PHRASE+'/5','volume'))

    def test_no_claim(self):
        q=zeros(3)
        self.assertFalse(q['hit'].any())
        self.assertFalse(np.isfinite(q['raw']).any())
        self.assertTrue((q['id']==-1).all())

    def test_bag(self):
        self.assertEqual(clean_terms("NYC ridge coast ridge"),('coast','ridge'))

    def test_vote(self):
        v=np.array([-1,1,0,0,1,0])
        a=panel(np.arange(60,54,-1),v,70)
        self.assertAlmostEqual(a[1],.5)
        self.assertAlmostEqual(a[2],1/6)
        with self.assertRaises(AssertionError):panel(np.arange(60,54,-1),v,60)


if __name__=='__main__':unittest.main()
