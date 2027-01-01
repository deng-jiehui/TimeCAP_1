"""Publishing time and scheduled time are independent. Do not backfill revisions."""
import unittest
from datetime import datetime,date,timedelta,timezone
from types import SimpleNamespace
import numpy as np
from value_purchaseschedule import section,plan,effective,availability,local,AREA,DELAY
from value_publishnow import period,grouped,summarize,card


class TestScheduled(unittest.TestCase):
    def test_admission(self):
        d=date(2020,3,16)
        stamps=SimpleNamespace(creation_date=local(d)-timedelta(days=1),modification_date=local(d)+timedelta(hours=13))
        a=availability(d,stamps)
        self.assertEqual(a,int(stamps.modification_date.timestamp()+DELAY*3600))
        stamps.modification_date=local(d)+timedelta(days=2)
        with self.assertRaises(ValueError):availability(d,stamps)
        stamps.modification_date=datetime(2020,3,16,8,3)
        with self.assertRaises(ValueError):availability(d,stamps)

    def test_table(self):
        text=('March 16, 2020 Bank of Japan\nPresentation about outright purchases of corporate bonds.\n'
             'Section one. Outright purchases of corporate bonds.\n'+(' '*600)+'Auction  Exercise\n'
             'April 7, 2020 April 13, 2020\nApril 20, 2020 April 24, 2020')
        parsed=section(text,date(2020,3,16))
        self.assertEqual(parsed,[(date(2020,4,7),date(2020,4,13)),(date(2020,4,20),date(2020,4,24))])
        for bad in [text.replace('April 20','March 11'),text.replace('April 24','April 20'),
                    text.replace('Auction','Earlier'),text.replace('Bank of Japan','Unofficial')]:
            with self.assertRaises(ValueError):section(bad,date(2020,3,16))

    def test_latest(self):
        first=dict(issuer='test',day='2019-05-01',title='Issued',release=9,
                   notes=[dict(first=20,last=27,event='auction',date='2019-06-01')])
        updated=first|dict(release=12,notes=[dict(first=44,last=48,event='exercise',date='2019-06-02')])
        versions=[first,updated]
        self.assertEqual(effective(versions,9),-1)
        self.assertEqual(plan(versions,12,20,27),(0,first['notes']))
        self.assertEqual(plan(versions,13,20,27),(1,[]))
        self.assertEqual(plan(versions,10,27,31),(0,[]))
        self.assertEqual(plan(versions,10,15,20),(0,[]))
        self.assertEqual(plan(versions,13,40,45),(1,updated['notes']))
        self.assertNotIn('2019-06-02',card(first,first['notes']))
        self.assertIn('planned',card(updated,updated['notes']))

    def test_fresh(self):
        times=np.array([10,11,13,18,20,23,39]);owners=np.array([3,4,6,5,3,2,7])
        a=period(11,23,times);b=period(23,39,times)
        self.assertFalse((a&b).any())
        self.assertEqual(list(np.flatnonzero(a|b)),[1,2,3,4,5])
        g=list(grouped(owners,np.arange(len(owners))))
        self.assertEqual(g[1][0],3)
        self.assertEqual(g[1][1].tolist(),[0,4])
        np.testing.assert_allclose(summarize(np.eye(2)),[2**-.5,2**-.5])
        self.assertFalse(list(grouped(owners,np.array([],int))))


if __name__=='__main__':unittest.main()
