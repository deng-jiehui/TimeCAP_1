"""Checks with no network and no outcome access."""
import unittest
from datetime import date
from value_issuertext import (np,provider,release_day,timestamp,available,DAY,recent,DELAY,LINKS,
      Counter,USERS)


class TestIssuerText(unittest.TestCase):
    def test_hosts(self):
        self.assertEqual(Counter(provider(u)[1]for u in LINKS),{v[1]:12 for v in USERS.values()})
        self.assertEqual(len(set(LINKS.values())),60)
        self.assertEqual(len(set(u.split('/')[2]for u in LINKS)),5)
        self.assertFalse(any('/FY-2022-Q2/' in u for u in LINKS))

    def test_origin(self):
        for url in ('http://www.apple.com/newsroom/','https://www.apple.com.example.org/post',
                    'https://s2.q4cdn.com/1/release.pdf','https://www.microsoft.com/file?a=b'):
            with self.assertRaises(ValueError):provider(url)

    def test_first_printed_day(self):
        self.assertEqual(release_day('Exhibit 99.1 — Jan. 27, 2021. Period ended December 31, 2020.'),
                         date(2021,1,27))
        with self.assertRaises(ValueError):release_day('year 2020 quarter end')
        with self.assertRaises(ValueError):release_day('Release January 25, 2022')

    def test_no_early_or_intraday(self):
        d=date(2020,3,8)
        t=timestamp(d)
        self.assertEqual(available(t+8*3600,d),t+23*3600)
        with self.assertRaises(ValueError):available(t-1,d)
        d=date(2020,11,1);t=timestamp(d)
        self.assertEqual(available(t+23*3600,d),t+25*3600)
        self.assertEqual(available(t+25*3600-5,d),t+25*3600-5+DELAY)

    def test_open_cut(self):
        ts=np.array([5,6,19,20,20,21])
        self.assertEqual(ts[recent(ts,20,14)].tolist(),[6,19])
        self.assertEqual(ts[recent(ts,21,1)].tolist(),[20,20])


if __name__=='__main__':unittest.main()
