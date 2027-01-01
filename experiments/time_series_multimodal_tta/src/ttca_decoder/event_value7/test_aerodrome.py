import unittest
from value_aerodrome import (parse,choose,instant,datetime,UTC,H,spans,LAG)


class Terminal(unittest.TestCase):
    def setUp(self):
        self.t=int(datetime(2014,12,31,23,tzinfo=UTC).timestamp())
        self.text=b'TAF AMD KHOU 312321Z 0100/0124 P6SM -RA BKN020 TEMPO 0100/0102 2SM TSRA FM010100 P6SM SKC='

    def test_boundary(self):
        x=parse('KHOU',self.t,self.text)
        self.assertTrue(x['amended'])
        self.assertEqual(x['issued'],self.t+21*60)
        self.assertEqual(x['ts'],x['issued']+LAG)
        self.assertEqual(x['b']-x['a'],24*H)
        self.assertEqual(x['groups'][0]['b'],self.t+2*H)
        self.assertEqual(x['groups'][1]['b'],self.t+3*H)
        self.assertEqual(x['groups'][2]['b'],x['b'])

    def test_same_start(self):
        x=parse('KHOU',self.t,self.text.replace(b'-RA',b'-RA FM010000 5SM SN'))
        self.assertEqual(len(x['groups']),3)
        self.assertEqual(x['groups'][0]['body'],'5SM SN BKN020')

    def test_do_not_resurrect(self):
        q=dict(nominal=self.t,**parse('KHOU',self.t,self.text))
        r=dict(ts=q['ts']+1,error='retracted')
        times=[q['ts'],r['ts']]
        for k,why in enumerate(['missing','ok','invalid']):
            self.assertEqual(choose([q,r],times,times[0]+k,q['a'],q['b'])[1],why)
        self.assertEqual(choose([q],times[:1],q['ts']+1,q['b'],q['b']+H)[1],'disjoint')

    def test_untrusted(self):
        for code in ('012401','3301','0000','3430'):
            with self.assertRaises(ValueError):instant(code,self.t)
        for a,b in [(b'0124',b'0224'),(b'TEMPO',b'BECMG'),(b'KHOU',b'KJFK'),(b'FM010100',b'FM020600')]:
            with self.assertRaises(ValueError):parse('KHOU',self.t,self.text.replace(a,b))


if __name__=='__main__':unittest.main()
