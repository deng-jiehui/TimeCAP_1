import unittest
from datetime import datetime,timezone

import numpy as np
import value_nydesk as raw
import value_deskresults as release


class DeskOperations(unittest.TestCase):
    def test_no_skipped_quarter(self):
        windows=list(raw.groups())
        self.assertEqual(windows[0][0],str(raw.START))
        self.assertEqual(windows[-1][1],str(raw.END))
        for (_,end),(start,_)in zip(windows,windows[1:]):
            self.assertEqual(str(raw.date.fromisoformat(end)+raw.timedelta(days=1)),start)

    def test_eastern_update_after_close_plus_buffer(self):
        for day,expected in (('2021-01-11',19),('2021-07-01',18)):
            ts=release.availability(day,'13:15',day+' 13:15:32')
            d=datetime.fromtimestamp(ts,timezone.utc)
            self.assertEqual((d.hour,d.minute,d.second),(expected,15,32))

    def test_unknown_or_delayed_updates_abstain(self):
        self.assertIsNone(release.availability('2020-01-01',None,'2020-01-01 12:11:23'))
        self.assertIsNone(release.availability('2020-01-01','08:00','2020-02-01 16:12:00'))
        self.assertIsNone(release.availability('2020-01-01','08:00','2020-01-01 07:59:00'))

    def test_only_totals_retained(self):
        data=dict(operationId='r',operationDate='2020-11-11',operationType='Reverse Repo',term='Overnight',
              auctionStatus='Results',closeTime='13:15',lastUpdated='2020-11-11 13:18:00',
              totalAmtSubmitted=45,totalAmtAccepted=43,details=[{'private':'other'}])
        meta=dict(service='rp',source='link')
        v,msg=release.parse(meta,data)
        self.assertEqual(msg,'included')
        self.assertNotIn('private',str(v))
        self.assertEqual(release.parse(meta,data|dict(totalAmtAccepted=47))[1],'totals')
        self.assertEqual(release.parse(meta,data|dict(totalAmtAccepted=None))[1],'incomplete')

    def test_known_at_cutoff_strict_lag_and_tie(self):
        a=np.array([10,19,29],int)
        self.assertEqual(release.lookup(a,29,0),(1,0))
        self.assertEqual(release.lookup(a,30,0),(2,1))
        self.assertEqual(release.lookup(a,30,11),(0,-1))
        self.assertEqual(release.lookup(a,30+release.FRESHNESS,0),(-1,-1))
        self.assertEqual(release.lookup(np.array([10,19,19]),30,0),(-1,-1))


if __name__=='__main__':unittest.main()
