"""Check full-pipeline lookup accounting and distinguish votes from majority policy."""
import unittest
import numpy as np

from value_fullcost import count,COLUMNS
from value_decisions import latest,parse,exact,values,NAME,signature


class AccountingTest(unittest.TestCase):
    def test_subscriptions_are_calls(self):
        d={k:np.array(v)for k,v in zip(COLUMNS,[[1,0,1],[1,0,0],[1,0,0],[1,0,0],[1,0,0]])}
        x=count(d)
        self.assertEqual([x[k]for k in ('calls','covered','no_lookup','extra','common')],[6,2,1,2,4])

    def test_misalignment(self):
        with self.assertRaises(AssertionError):
            count({k:np.zeros(i)for i,k in enumerate(COLUMNS)})


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.tail='the target range for the federal funds rate '
        self.a='The Committee decided today to lower '+self.tail+'to 1-1/2 to 1-3/4 percent.'
        self.b='The Committee decided to lower '+self.tail+'by 1/4 percentage point, to 1-1/4 to 1-1/2 percent.'
        self.c='Some preferred to maintain '+self.tail+'at 1-3/4 to 2 percent.'

    def test_majority_only(self):
        self.assertEqual(parse(self.a+' '+self.c),parse(self.a))
        self.assertIsNone(parse(self.c))
        self.assertEqual(parse(self.b)[:2],(exact('5/4'),exact('1-1/2')))
        with self.assertRaises(ValueError):parse(self.a+' '+self.b)

    def test_lag_and_fractions(self):
        docs={str(i):dict(body=b,ts=i*10+2,issued=i*10+1,title=NAME,url='none',content=signature(b))
               for i,b in enumerate([self.a,self.c,self.b])}
        a,c,b=list(values(docs));self.assertIsNone(c['lo'])
        self.assertIsNone(a['delta_bp']);self.assertEqual(b['delta_bp'],-25.)
        self.assertEqual(latest([a,c,b],22),a)
        self.assertEqual(latest([a,c,b],23),b)
        self.assertIsNone(latest([a,c,b],30,age=7))
