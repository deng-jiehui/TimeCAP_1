import unittest
from value_stationletters import (outcome,observed,date_clock,OFFSET,WAIT,decode,COLUMNS,np,edition,as_bytes)


class Station(unittest.TestCase):
    def test_codes(self):
        for code,v in {'-RA':(0,1,1),'RASN':(1,1,0),'+SHRA':(1,1,0),'RA':(1,1,0),
                       'DZ':(0,0,0),'SN':(0,0,0),'TSRA':(1,1,0),'-TSRA':(0,1,1),
                       'BKN005 RMK RA':(0,0,0),'BKN020':(0,0,0)}.items():
            self.assertEqual(tuple(outcome('KABC 070508Z '+code)[:3]),v)

    def test_maturity(self):
        t=date_clock('2014-09-07 05:00')
        n=[(i,'2014-09-07 '+d,'KABC 07'+d.replace(':','')+'Z '+v)
           for i,(d,v)in enumerate([('04:51','RA'),('05:09','+RA'),('05:00','SN'),('05:00','-RA'),
                       ('05:03','COR'),('05:20','SHRA')])]
        a,c=observed('ABC',n,t+OFFSET+WAIT+1)
        self.assertEqual(c['ambiguous'],2)
        self.assertEqual(c['correction'],1)
        self.assertEqual(a[t][2],0)
        self.assertEqual(observed('ABC',n,t+OFFSET+WAIT)[0],{})

    def test_missing(self):
        a=decode(dict(time=0,fields={'PPO':['0','999','1']+['']*22}))
        self.assertEqual(a.shape,(25,len(COLUMNS)))
        self.assertTrue(np.isnan(a[1,0]))
        self.assertEqual(a[0,0],0)
        self.assertTrue(np.isnan(a[:,1:]).all())
        with self.assertRaises(AssertionError):edition('201601',22)
        with self.assertRaises(ValueError):as_bytes(dict(v=float('nan')))


if __name__=='__main__':unittest.main()
