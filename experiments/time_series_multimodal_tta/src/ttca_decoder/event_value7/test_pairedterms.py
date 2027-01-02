"""Behavior when an event mentions the wrong target, release, geography or instrument."""
import unittest
from unittest.mock import patch
import value_pairbrief as b
import value_pairlessonsseq as c
import value_pairedterms as w
import value_nominatebefore as n


class Checks(unittest.TestCase):
    def setUp(self):
        self.ids={0:dict(role='LOCAL',key='TXZ213',name='HARRIS'),
            1:dict(role='REFERENCE',key='TXZ163',name='HOUSTON'),
            2:dict(role='REFERENCE',key='XLF',name='US financials')}
        self.permitted={frozenset((0,1)):6}

    def parse(self,q,relaxed=False):return w.parse_pair(q,self.ids,self.permitted,relaxed)

    def test_conflict(self):
        self.assertEqual(self.parse('LOCAL TXZ163 | REFERENCE TXZ213',True),('conflict',-1))
        self.assertEqual(self.parse('LOCAL TXZ213 | REFERENCE TXZ163'),('ok',6))
        self.assertEqual(self.parse('REFERENCE TXZ163 (HOUSTON) | LOCAL TXZ213 (HARRIS)'),('ok',6))
        self.assertEqual(self.parse('LOCAL TXZ213 | REFERENCE TXZ163 HARRIS'),('unknown',-1))

    def test_unsupported(self):
        for s,v in [('STOP','stop'),('Texas','syntax'),('TXZ213 | TXZ163','role'),
                    ('LOCAL TXZ213 | LOCAL TXZ213','duplicate'),('REFERENCE XLF | LOCAL TXZ213','incomparable')]:
            self.assertEqual(self.parse(s),(v,-1))
        self.assertEqual(self.parse('TXZ213 | TXZ163',True),('ok',6))

    def test_full_name(self):
        market='S&P 500 US cash stock index'
        self.assertTrue(b.direct('the S&P 500 US stock index tomorrow?',market,False))
        self.assertFalse(b.direct('the Nikkei 225 Japanese stock index',market,False))
        self.assertFalse(b.direct('Houston','HOUSTON',False))
        self.assertTrue(b.direct('Houston','HARRIS',True))
        self.assertFalse(b.direct('Westchester','Chester',False))

    def test_full_query(self):
        items={'first':{'title':'cold temperatures'},'second':{'title':'rain day'}}
        with patch.object(c,'index',return_value=items):
            self.assertEqual(c.recover('task','NEW cold temperatures in city'),'first')
            self.assertEqual(c.recover('task','NEW rain days'),'')
            self.assertEqual(c.recover('task','NEW rain day cold temperatures'),'')
        self.assertFalse(set(n.OLD)&set(n.NEW))
        self.assertEqual(set(n.OLD)|set(n.NEW),set(c.FACTOR))


if __name__=='__main__':unittest.main()
