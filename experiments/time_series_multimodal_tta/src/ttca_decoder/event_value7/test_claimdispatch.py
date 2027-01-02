"""Check attribution, joins, event deduplication and the clock audit without any archive."""
from unittest import TestCase
from collections import Counter
from datetime import datetime,timezone
import numpy as np
import value_dispatchindex as d
import value_quotelag as q
import value_quotetime as t
import value_claimcheck as c
import value_claimaudit as a


def news(url,date='20200330',stamp='20200330120000'):
    x=[b'']*61
    for i,s in [(1,date),(6,'Treasury'),(28,'03'),(29,'1'),(30,'2.0'),(34,'-0.7'),(59,stamp),(60,url)]:
        x[i]=s.encode()
    return b'\t'.join(x)


def stamp(date):return int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp())


class StoryTest(TestCase):
    def test_span(self):
        self.assertEqual(c.assess('BEAT | rising profits','Rising profits'),('BEAT','BEAT'))
        self.assertEqual(c.assess('BEAT | rising profits','Rising fees'),('unsupported','BEAT'))
        self.assertEqual(c.assess('Rising shares','Rising shares'),('invalid',''))
        self.assertEqual(c.assess('MISS | -','no -'),('unsupported','MISS'))

    def test_short(self):
        self.assertFalse(list(c.find_parts('No earnings. A beat in prices.', 'earnings',{'beat'})))
        self.assertEqual(len(list(c.find_parts('earnings beat last year', 'earnings',{'beat'}))),1)
        self.assertEqual(sum(len(s.split())for s in a.REVIEW.values()),41)

    def test_qualified(self):
        self.assertEqual(d.address('http://www.example.com/track?a=3&utm_medium=x'),
                         d.address('https://example.com/track/?a=3'))
        self.assertNotEqual(d.address('https://example.com/track?a=3'),
                            d.address('https://example.com/track?a=4'))
        self.assertIsNone(d.address('idk'))
        self.assertIsNone(d.address('https://x@y.net/orange'))
        self.assertIsNone(d.address('https://earth.org:99/test'))
        self.assertNotIn('qwerty',d.address('https://x.net/source?source=qwerty')[2])

    def test_asof(self):
        m=Counter();key='https://example.net/japan-report'
        day=stamp('2020-03-30T12:00');seen=set()
        seq=[news(key),news(key+'?utm_campaign=1'),news(key,stamp='20200330121500'),
             news(key,date='20200328'),news(key,date='20200331'),news(key,date='20200329')]
        a=list(d.group(seq,day,seen,m))
        self.assertEqual(len(a),1)
        self.assertEqual(len(a[0][-1]),2)
        self.assertEqual(m['valid'],3)
        self.assertEqual(m['outside_day'],2)
        self.assertEqual(m['bad_batch'],1)
        self.assertFalse(list(d.group([news(key)],day,seen,m)))
        self.assertEqual(m['prior_rows'],1)

    def test_strict(self):
        cut=stamp('2020-03-30T12:00')
        self.assertEqual(d.issued(cut,0),cut-d.HOLD-d.BUCKET)
        self.assertEqual(d.issued(cut+1,0),cut-d.HOLD)

    def test_clock(self):
        for day,lag,us,eu in [('2019-11-27T21:00',0,0,0),('2020-05-06T20:00',-60,1,1),
                               ('2020-03-19T20:00',0,1,0)]:
            x=t.corrected(dict(ts=stamp(day),lag=lag,eu=eu,us=us))
            self.assertEqual(x['eu_agrees'],1)
            self.assertEqual(x['us_agrees'],int(us==eu))

    def test_overlap(self):
        x=np.arange(90,dtype=float).reshape(3,-1)
        z=x*2+1;z[1,:12]=np.nan;z[2]=2
        a=q.correlation(x,z)
        self.assertAlmostEqual(a[0],1)
        self.assertTrue(np.isnan(a[1:]).all())


if __name__=='__main__':
    import unittest
    unittest.main()
