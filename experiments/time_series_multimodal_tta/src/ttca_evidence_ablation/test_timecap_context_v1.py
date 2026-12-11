"""Regression checks for visibility of case outcomes and stability of class decisions."""
import unittest

import numpy as np
from scipy.special import softmax

from architecture_fusion import scores
from timecap_context_v1 import case_evidence, classify, protected_mix


class TimeCAPContextTests(unittest.TestCase):
    def test_release_times(self):
        rng = np.random.default_rng(2026)
        task = 'finance_sp500'
        dates = np.arange('2020-01-01','2020-02-10',dtype='datetime64[D]')
        bank = dict(task=task, ids=np.array([f'train{i}' for i in range(40)]),
                    origin=dates, issued=dates-1, window_end=dates,
                    labels=np.arange(40)%3, outcome_available=dates+1,
                    windows=rng.normal(size=(40,20,2)),context=rng.normal(size=(40,2)))
        origins = dates[[32,33,38,39]]
        q = dict(task=task, ids=np.array(['early','ready','late_signal','missing_signal']),
                 windows=bank['windows'][:4], context=bank['context'][:4],
                 origin=origins, window_end=origins, issued=origins-1)
        q['issued'][2:] = [origins[2], np.datetime64('NaT')]
        p,r = case_evidence(task,bank,q)
        self.assertTrue(np.isfinite(p[1]).all())
        np.testing.assert_array_equal(np.sort(r[1]),np.arange(32))
        self.assertTrue(np.isnan(p[[0,2,3]]).all())
        bank['labels'][32:] = 0
        bank['context'][32:] *= 1e12
        after, _ = case_evidence(task,bank,q)
        np.testing.assert_array_equal(p,after)
        bank['issued'][0]=dates[0]
        self.assertTrue(np.isnan(case_evidence(task,bank,q)[0]).all())
        q['window_end'] = q['origin'] + 1
        with self.assertRaises(ValueError):
            case_evidence(task,bank,q)

    def test_protected_weights_and_reader(self):
        rng = np.random.default_rng(2026)
        for task, nc in [('finance_nikkei',3),('healthcare_positive',2)]:
            enc = rng.dirichlet(np.ones(nc),size=140)
            case = rng.dirichlet(np.ones(nc),size=140)
            enc[0] = 1/nc
            case[0] = np.eye(nc)[-1]
            case[1:10] = np.nan
            for vote in range(nc):
                actual=classify(task,enc,case,lambda i:np.full(len(i),vote))
                base=softmax(scores(enc,vote,.05),axis=-1)
                mixed,w=protected_mix(base,case)
                np.testing.assert_array_equal(mixed.argmax(1),base.argmax(1))
                np.testing.assert_array_equal(actual['prediction'],base.argmax(1))
                np.testing.assert_array_equal(mixed[1:10],base[1:10])
                self.assertTrue(np.all((w>=0)&(w<=.75)))
                self.assertTrue((actual['score_lower']<=mixed+1e-14).all())
                self.assertTrue((actual['score_upper']>=mixed-1e-14).all())
            tie = np.full((1,nc),1/nc)
            mixed, w = protected_mix(tie,case[:1])
            np.testing.assert_array_equal(mixed,tie)
            self.assertEqual(w[0],0)


if __name__=='__main__':
    unittest.main()
