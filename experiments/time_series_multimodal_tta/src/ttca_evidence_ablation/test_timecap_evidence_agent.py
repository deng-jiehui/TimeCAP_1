import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from timecap_evidence_agent import Sources, market_features, ili_features, predict_with_agent
from verify_timecap_context_v1 import OUT as RELEASE


class QueryTests(unittest.TestCase):
    def test_finance_sees_only_prior_closes(self):
        days = pd.to_datetime(['2024-01-03','2024-01-21'])
        idx = pd.date_range('2024-01-01',periods=3)
        vals, stamps = market_features(days,[pd.Series([10,11,999],idx),pd.Series([13,14,999],idx)])
        self.assertAlmostEqual(vals[0,0], np.log(11))
        self.assertTrue(np.isnan(vals[1]).all())
        self.assertEqual(pd.Timestamp(stamps[0]), idx[1])

    def test_clinical_vintage_and_gap(self):
        ends = pd.date_range('2024-01-06',periods=5,freq='7D')
        f = pd.DataFrame(dict(end=ends,released=ends+pd.Timedelta(days=6),value=[2,3,4,5,99]))
        days = pd.to_datetime(['2024-02-06','2024-02-09'])
        values, _ = ili_features(days,f)
        np.testing.assert_array_equal(values,[[5,1,3],[5,1,3]])
        self.assertTrue(np.isnan(ili_features(days,f.drop(index=2))[0]).all())

    def test_seven_task_archive_fallback(self):
        from ablation_stats import DATASETS
        with TemporaryDirectory() as temp:
            for ds in DATASETS:
                with self.subTest(ds=ds), np.load(RELEASE/ds/'bank.npz') as bank, np.load(RELEASE/ds/'queries.npz') as q:
                    query = {k:(q[k] if k=='task' else q[k][:1]) for k in
                             ('task','ids','windows','window_end','origin','encoder')}
                    client = Mock()
                    z = predict_with_agent(ds,bank,query,lambda i:q['reader_votes'][:1][i],Sources(temp,True,client))
                    client.get.assert_not_called()
                    self.assertTrue((z['neighbors']!='').all())
                    np.testing.assert_allclose(z['context'],q['context'][:1],atol=1e-6)

    def test_no_network_no_evidence(self):
        ds='finance_sp500'
        with TemporaryDirectory() as temp, np.load(RELEASE/ds/'bank.npz') as bank, np.load(RELEASE/ds/'queries.npz') as q:
            query={k:(q[k] if k=='task' else q[k][:1]) for k in q.files}
            # Deliberately provide prefilled (wrong) context: agent must ignore it.
            query['context']=np.zeros((1,4))
            client=Mock()
            def missing_archive(*args):
                raise FileNotFoundError('missing')
            with patch('timecap_evidence_agent.archived',new=missing_archive):
                z=predict_with_agent(ds,bank,query,lambda i:query['reader_votes'][i],Sources(temp,True,client))
            client.get.assert_not_called()
            self.assertTrue(np.isnan(z['context']).all())
            self.assertEqual(z['case_weight_upper'][0],0)


if __name__=='__main__':
    unittest.main()
