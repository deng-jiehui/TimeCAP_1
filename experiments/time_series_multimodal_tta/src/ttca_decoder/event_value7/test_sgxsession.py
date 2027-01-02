import unittest
import io
from datetime import date,datetime,timezone
from zipfile import ZipFile
import numpy as np
import value_sgxsource as api
import value_sgxsession as session


def example(month='03',series='NKH20',volume='99'):
    return ['20200310','NK',month,'2020','17000','20000','16900','19000','18800',volume,'210',series]


class Settlement(unittest.TestCase):
    def test_publisher_lag_and_market_holiday(self):
        d=date(2020,4,9)
        t=api.visible(d,(2020,4,10,6,0,0),{date(2020,4,10)})
        self.assertEqual(datetime.fromtimestamp(t,timezone.utc),datetime(2020,4,13,7,tzinfo=timezone.utc))

    def test_archive_repackaged_after_session(self):
        d=date(2021,12,30)
        t=api.visible(d,(2022,1,7,5,27,28),set())
        self.assertEqual(datetime.fromtimestamp(t,timezone.utc),datetime(2022,1,7,6,27,28,tzinfo=timezone.utc))

    def test_archive_single_day_only(self):
        def payload(a):
            f=io.BytesIO()
            with ZipFile(f,'w')as z:
                z.writestr('session.csv','\n'.join(','.join(r)for r in [api.COLUMNS,*a]))
            return f.getvalue()
        d,info,rows=api.contents(payload([]))
        self.assertIsNone(d)
        self.assertEqual(rows,[])
        d,info,rows=api.contents(payload([example()]))
        self.assertEqual(d,date(2020,3,10))
        self.assertEqual(rows,[example()])
        y=example();y[0]='20200311'
        with self.assertRaises(AssertionError):api.contents(payload([example(),y]))

    def test_require_correct_contract(self):
        self.assertIsNone(session.parse(example('01')))
        self.assertIsNone(session.parse(example(volume='0')))
        for j,v in [(1,'OTHER'),(8,'nan'),(6,'18000'),(4,'0'),(10,'-9')]:
            r=example();r[j]=v
            self.assertIsNone(session.parse(r))

    def setUp(self):
        a=session.parse(example())
        b=session.parse(example('04','NKJ20','200'))
        self.book=[dict(day='a',id=1,time=10,series={'NKH20':a,'NKJ20':b|dict(volume=1,settle=15000.)}),
                   dict(day='b',id=2,time=20,series={'NKH20':a,'NKJ20':b})]

    def test_current_largest_but_previous_same_instrument_only(self):
        q=session.match(self.book,21,0,20)
        self.assertEqual(q['left']['settle'],15000.)
        self.assertEqual(q['right']['series'],'NKJ20')
        self.assertAlmostEqual(session.features(q,21)['return'][0],np.log(18800./15000))
        self.book[0]['series'].pop('NKJ20')
        self.assertIsNone(session.match(self.book,21,0))

    def test_no_late_or_simultaneous(self):
        self.assertIsNone(session.match(self.book,20,0))
        self.assertIsNone(session.match(self.book,21,1))
        self.assertIsNone(session.match(self.book,22,0,21))
        self.assertIsNone(session.match(self.book,session.CAP+11,0))
        self.book[0]['time']=20
        self.assertIsNone(session.match(self.book,21,0))

    def test_no_holdout_or_unpublished_row_to_select_contract(self):
        x=session.match(self.book,21,0)
        self.book.append(dict(id=3,day='c',time=21,series={}))
        self.assertEqual(x,session.match(self.book,21,0))
        self.assertIsNone(session.match(self.book,22,0))

    def test_missing_file_no_cross_gap(self):
        self.book[1]['id']=3
        self.assertIsNone(session.match(self.book,21,0))

    def test_tied_volumes_do_not_choose_an_arbitrary_expiry(self):
        self.book[1]['series']['NKJ20']['volume']=99.
        self.assertIsNone(session.match(self.book,21,0))


if __name__=='__main__':unittest.main()
