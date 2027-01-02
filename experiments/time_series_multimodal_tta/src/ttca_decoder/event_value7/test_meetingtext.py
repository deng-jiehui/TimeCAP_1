import unittest
from value_meetingtext import timestamp,parse_day,authenticate,visible,LIFE,normalized


def row():
    return dict(category='opinion',listed='2019-05-21',title='Meeting April 2019',url='x',raw='id')


class Edition(unittest.TestCase):
    def test_embargo(self):
        t=timestamp('2019-05-21',parse_day('2019-05-25'))
        self.assertEqual(t,parse_day('2019-05-25').timestamp()+36*3600)
        self.assertEqual(timestamp('2019-05-25',parse_day('2019-05-21')),t)
        e=[dict(published=t)]
        self.assertEqual(visible(e,t),[])
        self.assertEqual(visible(e,t+1),[0])
        self.assertEqual(visible(e,t+LIFE),[0])
        self.assertEqual(visible(e,t+LIFE+1),[])

    def test_preserve(self):
        raw=['Bank of Japan. '+('An example with sufficiently many words. '*20),'another page']
        item=authenticate(row(),parse_day('2019-05-20'),raw)
        self.assertEqual(item['pages'],2)
        self.assertEqual(item['fingerprint'],normalized(' '.join(raw)))
        self.assertEqual(item['body'],'\n'.join(raw))
        self.assertTrue(item['spans'])

    def test_reject_missing(self):
        with self.assertRaises(ValueError):authenticate(row(),parse_day('2020-05-01'),[])
        with self.assertRaises(ValueError):authenticate(row(),parse_day('2020-05-01'),['No source specified. '*30])
        with self.assertRaises(ValueError):authenticate(row(),parse_day('2024-01-01'),['Bank of Japan. '*30])


if __name__=='__main__':unittest.main()
