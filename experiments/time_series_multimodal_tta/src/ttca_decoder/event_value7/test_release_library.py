import unittest
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import value_positionfiles as files
import value_positionledger as weekly
import value_rainhours as hour


class Filing(unittest.TestCase):
    def test_bad_archive(self):
        s=BytesIO()
        with ZipFile(s,'w') as w:
            w.writestr('test.txt','Market_and_Exchange_Names,Open_Interest_All\n1,2\n')
        self.assertEqual(files.decode(s.getvalue())[-1],[['1','2']])
        with self.assertRaises(ValueError):files.decode(b'a'*(files.MAX_BYTES+1))
        with self.assertRaises(AssertionError):files.file(2022)
        with ZipFile(s,'a')as w:w.writestr('test2.txt','unexpected')
        with self.assertRaises(AssertionError):files.decode(s.getvalue())

    def test_ledger(self):
        k='097741'
        def pair(n,w):
            return [weekly.NAMES[k]+' - FUTURES','2001'+w,'2020-01-'+w,k,'','','',
                      n,*([2,3,1]*4),12,16,n-12,n-16,0,'units',k,'','','','FutOnly']
        a=weekly.read_row(pair(25,'07'))
        b=weekly.read_row(pair(26,'14'))
        y=weekly.features(a,b)
        self.assertAlmostEqual(y[1],np.log(26/25))
        self.assertAlmostEqual(y[2],-1/26)
        self.assertAlmostEqual(y[-1],-1/26+1/25)
        with self.assertRaises(AssertionError):weekly.features(b,a)
        broken=pair(27,'07');broken[8]=4
        with self.assertRaises(AssertionError):weekly.read_row(broken)

    def test_late_roll(self):
        d=weekly.DAY
        v=[dict(new=dict(day=i*d),x=np.full(len(weekly.MEASURES),float(i)))for i in [1,8]]
        ts=np.array([9*d,9*d+1,16*d,16*d+1,26*d])
        y,a,p=weekly.align(v,ts,8)
        np.testing.assert_array_equal(p,[-1,0,0,1,-1])
        self.assertTrue(np.isnan(y[p<0]).all())
        self.assertTrue(np.all(a[p<0]==0))
        np.testing.assert_array_equal(weekly.align(v,ts,15)[2],[-1,-1,-1,0,1])


class Weather(unittest.TestCase):
    def test_weather(self):
        self.assertEqual(hour.codes('RA BR RMK -RA TSRA'),(True,False,False,False,False,False,False))
        self.assertEqual(hour.codes('-SHRA'),(False,True,False,False,False,False,True))
        self.assertEqual(hour.codes('+TSRA'),(True,False,True,False,False,True,False))
        self.assertFalse(any(hour.codes('VCSH VCRA RMK +RA')))
        self.assertEqual(hour.codes('-RASN FZRA DZ'),(False,False,False,True,True,False,False))
        self.assertFalse(hour.codes('+RAPL')[0])

    def test_clock(self):
        rows=[(i,'2020-01-03 00:0'+m,'KNYC 03000'+m+'Z '+s)
             for i,(m,s)in enumerate([('1','RA'),('1','-RA'),('2','COR +RA'),('3','RA'),('4','NIL')])]
        rows.append((9,'2020-01-03 00:05','KNYC 030004Z TSRA'))
        r,c=hour.clean('NYC',rows)
        self.assertEqual([x[1]for x in r],[3])
        self.assertEqual(c,dict(original=1,ambiguous=2,correction=2,clock=1))

    def test_missing(self):
        h=hour.HOUR;t=10*h
        d=hour.index(np.array([t+hour.WAIT]),[(t-3*h,5,hour.codes('TSRA')),
            (t-h,6,hour.codes('RA')),(t-1,7,hour.codes('CLR')),(t,8,hour.codes('+RA'))])
        self.assertEqual(d['latest'][0,0],7)
        x,a=hour.summary(d,0)
        self.assertEqual(x[0,0],1)
        self.assertEqual(x[0,2],0)
        self.assertEqual(a[0],t-1+hour.WAIT)
        self.assertTrue(np.isnan(x[0,len(hour.TERMS):]).all())
        self.assertTrue(np.isnan(hour.summary(d,1)[0]).all())
        self.assertTrue(np.isnan(hour.summary(hour.index(np.array([t]),[]),0)[0]).all())

    def test_count_hours_not_reports(self):
        h=hour.HOUR;t=50*h
        entries=[(j*h+i,2*j+i,hour.codes('RA'if j%2 else '-RA'))for j in range(25,50)for i in (0,1)]
        d=hour.index(np.array([t+hour.WAIT]),entries)
        for lag in (0,1):
            x,a=hour.summary(d,lag)
            self.assertLess(a[0],t+hour.WAIT)
            self.assertEqual(x[0,-len(hour.TERMS)],12)
            self.assertEqual(x[0,-len(hour.TERMS)+1],12)


if __name__=='__main__':unittest.main()
