"""Only publication, capture and complete recorded text can admit a historical article."""
import unittest
from value_wireclock import consume,get_time,choose,usable,indexes,Counter,np,DAY,WINDOW,CUSHION,ORIGIN


def sample(**kw):
    return dict(source_domain=ORIGIN,url='https://'+ORIGIN+'/story',language='en',title='A public event',
        maintext='current announcement '*42,date_publish='2019-01-01 08:00:00',
        date_download='2019-01-01 09:00:00+00:00')|kw


def parse(**kw):
    return consume(sample(**kw),Counter(),2019,0,1,1900000000)


class Published(unittest.TestCase):
    def test_aware(self):
        self.assertEqual(get_time('2020-11-01 12:30:00-04:00'),get_time('2020-11-01 16:30:00'))
        self.assertIsNone(parse(date_download='2019-01-01 09:00:00'))
        self.assertIsNone(parse(date_modify='2019-01-01 09:00:01'))
        self.assertIsNone(parse(date_publish='2019-01-01 15:00:00'))

    def test_missing(self):
        self.assertIsNone(parse(maintext=None))
        self.assertIsNone(parse(maintext='abstract only'))
        self.assertIsNone(parse(date_publish=None))
        self.assertIsNone(parse(date_download='bad date'))
        self.assertIsNone(parse(url='https://example.org'))

    def test_available(self):
        d=parse()
        cut=d['available']
        self.assertEqual(cut,d['capture']+CUSHION)
        self.assertFalse(usable(d,cut))
        self.assertTrue(usable(d,cut+1))
        self.assertFalse(usable(d,d['stamp']+WINDOW+1))
        self.assertTrue(usable(d,d['stamp']+WINDOW))
        ix=indexes([d],np.array([cut,cut+1,cut+4*DAY]))
        self.assertEqual([x.tolist()for x in ix],[[],[0],[]])

    def test_no_later_substitution(self):
        a=parse()
        b=parse(maintext='later changed '*42,date_download='2019-01-01 11:00:00+00:00')
        c=parse(url='https://'+ORIGIN+'/copy',date_download='2019-01-01 12:00:00+00:00')
        cut=np.array([a['available']+60,c['available']+60])
        self.assertEqual(choose([b,a,c],cut,Counter()),[a])
        self.assertEqual(choose([a],cut,Counter()),[a])
        self.assertEqual(choose([a],cut+5*DAY,Counter()),[])
