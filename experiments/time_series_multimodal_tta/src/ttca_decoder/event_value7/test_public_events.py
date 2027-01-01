"""Availability boundary, field identity, premature rows and forecast-only model replay."""
import unittest
from datetime import datetime,timezone
import numpy as np
from collections import Counter
from value_forumposts import parse,DELAY
from value_tapetime import LENGTH,RESERVE,LAGGED,check
from value_barview import timed_rows,fields,period
from value_gradient import SEED,train,gb
from value_treestudy import expand


class Society(unittest.TestCase):
    def test_unlabelled_is_not_bearish(self):
        d=Counter();row=['0','$SPY headline','1584964231000','2020/03/23 07:50:31','None']
        cut=1584964231+DELAY
        self.assertIsNone(parse(row,cut,d))
        self.assertEqual(parse(row,cut+1,d)[2],0)
        row[3]='2020/03/23 08:50:31'
        self.assertIsNone(parse(row,cut+1,d))
        self.assertEqual(d['clock mismatch'],1)
        row[1]='$SPYI'
        row[3]='2020/03/23 07:50:31'
        self.assertIsNone(parse(row,cut+1,d))
        self.assertEqual(d['missing asset'],1)

    def test_rejected_and_earlier(self):
        d=Counter()
        self.assertIsNone(parse(['','','date','',''],1000,d))
        self.assertEqual(d['malformed'],1)
        post=['1','$SPY','1584964231400','2020/03/23 07:50:31','Bearish']
        self.assertEqual(parse(post,1584964234+DELAY,d)[:3],(1584964232+DELAY,1584964231400,-1))

    def test_reject_same_time_and_gap(self):
        t=np.array([0,300,900])
        d={'time':t,'released':t+LENGTH+RESERVE+LAGGED}
        self.assertIsNone(timed_rows(d,0,1200,20000))
        cutoff=d['released'][1]
        self.assertIsNone(timed_rows(d,0,600,cutoff))
        self.assertEqual(timed_rows(d,0,600,cutoff+1),slice(0,2))

    def test_trading_window(self):
        for month,end in ((3,20),(12,21)):
            cut=int(datetime(2020,month,24,end,tzinfo=timezone.utc).timestamp())
            begin,stop=period(cut,30,False)
            self.assertEqual(stop-begin,1800)
            self.assertLess(stop+RESERVE+LAGGED,cut)

    def test_no_made_up_history(self):
        item=np.array([[1.,1.1,.9,1.01,40.,2.]])
        first=fields(item,[item]*4)
        self.assertTrue(np.isnan(first['volume versus average']))
        self.assertAlmostEqual(fields(item,[item]*20)['volume versus average'],0.)

    def test_alignment_must_be_separated(self):
        with self.assertRaises(AssertionError):
            check({'0':{'0':dict(n=5000,rho=.98),'300':dict(n=5000,rho=.97)}})

    def test_learner_reproduction(self):
        rng=np.random.default_rng(SEED)
        x=rng.normal(size=(75,4))
        x[::3,1]=np.nan
        p=rng.dirichlet([1.,1.],size=75)
        target=rng.integers(0,2,size=len(x))
        fit=train(x,target,p,SEED)
        again=gb.Booster(model_str=fit.model_to_string())
        np.testing.assert_allclose(fit.predict(x,num_threads=1),again.predict(x,num_threads=1))
        np.testing.assert_array_equal(expand(p,np.zeros_like(p)),p)
