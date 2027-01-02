import unittest
from unittest.mock import patch
import numpy as np
from types import SimpleNamespace
import value_confarchive as c
import value_confrequests as rq
import value_industryfiles as files
import value_industryclock as ic
import value_eventrows as er
import value_eventjoin as ej
import value_asksets as qs
import value_setquery as query


class Press(unittest.TestCase):
    def test_edition(self):
        now=c.datetime(2020,4,30,12,3,tzinfo=c.UTC)
        x=c.release('20200429','Fri, 01 May 2020 14:03:06 GMT',now,now)
        self.assertEqual(x['at'],x['header']+c.DAY)
        with self.assertRaises(ValueError):c.instant(c.datetime(2020,4,28))
        with self.assertRaises(ValueError):c.release('20200502','Fri, 01 May 2020 14:03:06 GMT',now,now)
        records=[dict(held=1,at=100),dict(held=2,at=40)]
        self.assertEqual(c.choose(records,40),-1)
        self.assertEqual(c.choose(records,41),1)
        self.assertEqual(c.choose(records,101),1)
        self.assertEqual(c.choose(records,101,c.LATE),-1)

    def test_archive(self):
        self.assertEqual(rq.intent('Powell speech transcript'),rq.SPEECH)
        self.assertEqual(rq.intent('Powell press conference transcript'),rq.PRESS)
        self.assertEqual(rq.intent('Real-time Powell press conference transcript'),rq.LIVE)
        self.assertIsNone(rq.intent('Fed speech transcript'))
        def page(n):
            h='April 29, 2020 Chair Powell Press Conference FINAL Page %d of 2'%n
            return SimpleNamespace(extract_text=lambda:h)
        self.assertEqual(len(c.pages(SimpleNamespace(pages=[page(1),page(2)]),'20200429')),2)
        with self.assertRaises(AssertionError):c.pages(SimpleNamespace(pages=[page(1),page(1)]),'20200429')


class Markets(unittest.TestCase):
    def test_sources(self):
        self.assertIn('futures',files.source('ES'))
        self.assertIn('stocks',files.source('XLK'))
        self.assertEqual(len(files.NAMES),11)
        with self.assertRaises(KeyError):files.source('UNKNOWN')
        items=[dict(dst=b,lag=lag,rho=float(lag==0))for b in [0,1]for lag in ic.OFFSETS]
        self.assertEqual(ic.infer(items),0)
        next(v for v in items if v['dst']and v['lag']==60)['rho']=1.1
        self.assertIsNone(ic.infer(items))
        self.assertIsNone(ic.infer(items[:-1]))

    def test_prior(self):
        x=np.arange(6.)
        self.assertEqual(er.signal(x,3)[3],2.)
        self.assertTrue(np.isnan(er.signal(x,3)[2]))
        px=np.arange(20.,140.)[None,:,None]
        raw=np.broadcast_to(px,(1,120,5))
        ok=np.ones((1,120),bool)
        a=er.statistics(raw,ok,True)
        b=er.statistics(raw+100,ok,True)
        for k in ('move','late','early','reversal','range'):np.testing.assert_array_equal(a[k],b[k])
        ok[:,0:90]=False
        self.assertTrue(np.isnan(er.statistics(raw,ok,False)['hour']).all())

    def test_sparse(self):
        clock=np.array([0,1,5,7])
        with patch.object(ej,'series',return_value=dict(times=np.array([5,7]))),patch.object(ej,'tape',
          return_value=(np.array([0,1]),np.array([1,5]),np.arange(2),
                 np.ones((2,len(ej.FIELDS[ej.GROUP]))),np.array(['X','X']))):
            x=ej.align(ej.GROUP,clock,np.array([True,True,False,False]),0)
            np.testing.assert_array_equal(x['row'],[2,3])
            with self.assertRaises(AssertionError):ej.align(ej.GROUP,clock,np.zeros(4,bool),0)

    def test_feedback(self):
        t=np.arange(125)
        d=dict(times=t,end=t+1,ids=t,phase=(t>75).astype(int))
        seq=list(qs.batches(d))
        self.assertTrue(seq)
        for i,j in seq:
            self.assertGreaterEqual(len(i),qs.MIN)
            self.assertLess(max(d['end'][i]),min(t[j]))


class Parser(unittest.TestCase):
    def test_operator(self):
        for v in ['RATE relative>0 AND move<0','mean late','MIN late WHERE move>=late',
            'max middle if activity<0 or volume>5','range lateedge','STD hour']:
            a=query.parse(er.GROUP,v)
            self.assertEqual(query.parse(er.GROUP,a.text()),a)
        self.assertEqual(query.parse(ej.PAPER,'RATE @rates>0 AND @cuts>0').words(),('@cuts','@rates'))
        for v in ['rate @rates>0','max bogus','range late where','min late if @bad>0',
              'rate relative>0 and late<0 or move<0','rate move<=1 or late>0 or hour<0 or early>0',
              'print(x)','mean x+y','MIN late\nrate move>0','min move if hour>1e999','rate x=1']:
            self.assertIsNone(query.parse(er.GROUP,v))

    def test_empty(self):
        ids=np.array([0,0,1,1,2,4]);x=np.array([2.,4.,3.,5.,np.nan,0.])
        def calc(op):
            return query.aggregate(5,ids,x,np.isfinite(x),x>=4.,op)['value']
        np.testing.assert_equal(calc('rate'),[.5,.5,np.nan,np.nan,0.])
        np.testing.assert_equal(calc('mean'),[4.,5.,np.nan,np.nan,np.nan])
        self.assertTrue(np.isnan(calc('range')).all())
        self.assertTrue(np.isnan(calc('std')).all())


if __name__=='__main__':unittest.main()
