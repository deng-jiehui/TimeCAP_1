from unittest import TestCase
from types import SimpleNamespace
from datetime import datetime,timezone
from value_announced import codes,notice,usable
from value_bondlog import extract,extras,curves,validate_pdf,to_utc


class Announcements(TestCase):
    def test_area(self):
        self.assertEqual(codes('NYC001-002>004- NJC013-'),{'NYC001','NYC002','NYC003','NYC004','NJC013'})
        for invalid in ('001-','TXC201>120-','TXZ000-','CA075-','NZB006-'):
            self.assertEqual(codes(invalid),set())

    def test_area_is_per_segment(self):
        body=('TXC201-010155- /O.CAN.KHGX.SV.W.1000.140601T0100Z-140601T1000Z/ '
              'TXC205-010155- /O.NEW.KHGX.FF.W.1000.140601T0100Z-140601T1000Z/')
        at=to_utc('2014-06-01')+3600
        def events(txt):return list(notice(dict(ts=at,body=txt),'HGX','TXZ213'))
        self.assertFalse(events(body))
        self.assertFalse(events(body.replace('TXC205','TXC201').replace('KHGX','KMTR')))
        self.assertFalse(events(body.replace('TXC205','TXC201').replace('140601T1000Z','000000T0000Z')))
        event,=events(body.replace('TXC205','TXC199>202'))
        self.assertTrue(usable(event,at+3600,at+3600,at+86400))
        self.assertFalse(usable(event,at+1800,at+3600,at+86400))
        self.assertFalse(usable(event,at+3600,at+9*3600,at+86400))
        self.assertFalse(usable(event,at+2*86400,at+2*86400,at+3*86400))

    def test_preserve_published_timestamp(self):
        def test(d,other=None):
            return validate_pdf(SimpleNamespace(metadata=SimpleNamespace(creation_date=d,
                   modification_date=other)),'2019-01-03')
        dt=datetime(2019,1,3,13,0,tzinfo=timezone.utc)
        self.assertEqual(test(dt),dt.timestamp()+3600)
        self.assertFalse(test(dt.replace(tzinfo=None)))
        self.assertFalse(test(dt.replace(day=4)))
        self.assertFalse(test(dt,dt.replace(hour=14)))

    def test_ledger_agreement(self):
        row=dict(auction_date='2021-04-19',original_security_term='7-Year',
                 cusip='A003',bid_to_cover_ratio='1.31')
        text=('For Immediate Release April 19, 2021 TREASURY AUCTION RESULTS CUSIP Number A003\n'
              'Bid-to-Cover Ratio: $131/$100 = 1.31\nHigh Yield 1 2.4%\nMedian Yield 2 2.2%\n'
              'Primary Dealer 6 $30 $20\nTotal Competitive $131 $100')
        r=extract(text,row)
        self.assertEqual(r['dealer'],.2)
        self.assertAlmostEqual(r['tail'],.2)
        with self.assertRaises(AssertionError):extract(text,dict(row,bid_to_cover_ratio='1.32'))
        with self.assertRaises(AssertionError):extract(text,dict(row,cusip='AA'))

    def test_asof_maturity(self):
        def r(t,k,v):return dict(code='M',source_id=str(k),ts=t,measure=dict(years=10,ratio=v))
        a,b,c=list(extras([r(2,3,8),r(1,2,6),r(1,1,2)]))
        self.assertEqual((a['earlier'],b['earlier']),([],[]))
        self.assertEqual(c['features']['ratio_surprise'],4)
        self.assertEqual(c['earlier'],['1','2'])

    def test_next_business_day(self):
        header=b'Yields\nDate,1Y,2Y,5Y,10Y,30Y\n'
        original=header+b'2020/1/3,1,2,3,4,5\n2020/1/6,3,4,5,6,7\n'
        item,=curves('jp.csv',original)
        self.assertGreater(item['ts'],to_utc('2020-01-06')+1800)
        self.assertEqual(item['measure']['yield10'],4)
        other,=curves('jp.csv',original.replace(b',6,7',b',8,9'))
        self.assertEqual(item['measure'],other['measure'])
        self.assertEqual(item['body'],other['body'])
