import unittest
from value_zoneeditions import (Counter,parse,timestamp,BUFFER,datetime,distinct,intervals,SCALE,HOUR)


def example(code='TXZ213'):
    header=['FOUS54 KHGX 240324','AFMHGX','','AREA FORECAST MATRICES','NATIONAL WEATHER SERVICE',
            '924 PM CST SUN DEC 23 2012','',code+'-241015-','HARRIS-','INCLUDING THE CITIES OF...HOUSTON',
            '924 PM CST SUN DEC 23 2012','','DATE           12/23/12      MON 12/24/12']
    def line(title,values):return title.ljust(13)+''.join(f'{x:>3}'for x in values)
    for key,start in [('CST 3HRLY',15),('UTC 3HRLY',21)]:
        header.append(line(key,[f'{(start+3*i)%24:02d}'for i in range(20)]))
    for key,val in [('TEMP',60),('DEWPT',50),('POP 12HR',20),('QPF 12HR','.1')]:
        header.append(line(key,[val if '12HR'not in key or i%4==1 else ''for i in range(20)]))
    return ('\n'.join(header)+'\n$$\n').encode()


class TestZoneEdition(unittest.TestCase):
    def setUp(self):
        self.now=datetime(2012,12,24,3,28)

    def test_header(self):
        c=Counter();r,=parse('HGX',self.now,example(),c)
        self.assertTrue(r['central'])
        self.assertEqual(r['available'],timestamp(self.now)+BUFFER)
        self.assertEqual(r['periods'][0][1]-r['periods'][0][0],12*HOUR)
        self.assertEqual(r['points'][0][0],timestamp(datetime(2012,12,23,21)))

    def test_city(self):
        self.assertFalse(distinct('TXZ163','HGX'))
        self.assertTrue(distinct('TXZ213','HGX'))
        self.assertFalse(distinct('TXZ213','OKX'))
        self.assertFalse(list(parse('OKX',self.now,example(),Counter())))

    def test_issue(self):
        r=example().replace(b'240324',b'240824')
        self.assertFalse(list(parse('HGX',self.now,r,Counter())))

    def test_unaligned_amount(self):
        with self.assertRaises(ValueError):intervals({SCALE[1]:' 1 '},[7200])


if __name__=='__main__':unittest.main()
