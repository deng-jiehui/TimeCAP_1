import unittest
from value_clinicissues import (period,code,stamp,extract,document,date,DAY,LAG,HEAD,LABEL,latest)


def attachment(rows):
    head='<tr>'+''.join('<th>'+v+'</th>'for v in HEAD)+'</tr>'
    body=''.join('<tr>'+''.join('<td>'+v+'</td>'for v in row)+'</tr>'for row in rows)
    return ('<html><title>INFLUENZA Isolates Data TableWeek 41, Season 2016-2017</title><body>'+
      '<table><caption>'+LABEL+' 2016-2017 Season</caption>'+head+body+'</table></body></html>').encode()


class TestClinic(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(period(date(2021,1,2)),(2020,53))
        self.assertEqual(period(date(2017,1,7)),(2017,1))
        self.assertEqual(period(date(2016,10,8)),(2016,40))
        self.assertEqual(period(date(2017,9,9)),(2017,36))
        self.assertEqual(period(date(2015,1,3)),(2014,53))

    def test_late(self):
        d=date(2017,7,1)
        self.assertRaises(ValueError,stamp,d,'Fri, 07 Jul 2023 15:14:22 GMT')
        self.assertRaises(ValueError,stamp,d,'Sun, 02 Jul 2017 15:14:22 GMT')
        self.assertRaises(ValueError,stamp,d,'')
        t=stamp(d,'Fri, 07 Jul 2017 15:14:22 GMT')
        q=dict(day=str(d),available=t)
        self.assertIsNone(latest([q],t))
        self.assertIsNone(latest([q],t+3600,3600))
        self.assertIsNone(latest([q],t+15*DAY))
        self.assertEqual(latest([q,dict(day='2017-06-24',available=t+2)],t+4),q)

    def test_whole_series(self):
        d=date(2016,10,15)
        a=['201640','15','5','15','5','100','20']
        b=['201641','15','10','15','10','100','25']
        rows,rejected=document(d,attachment([b,a]))
        self.assertEqual([r['percent']for r in rows],[25.,20.])
        self.assertFalse(rejected)
        self.assertRaises(ValueError,document,d,attachment([a,a]))
        self.assertRaises(ValueError,document,d,attachment([a]))
        self.assertRaises(ValueError,document,d,attachment([b,a]).replace(b'Clinical',b'Public Health'))
        self.assertRaises(ValueError,extract,b[:-1]+['26'],d)
        self.assertRaises(ValueError,extract,b[:-2]+['0','25'],d)
        self.assertRaises(ValueError,extract,a,d)

if __name__=='__main__':unittest.main()
