import unittest
import numpy as np
from unittest.mock import patch
import value_releaseanswers as answers
import value_releasegain as gain
import value_releaseauditseq as trace
import value_leadfeedback as clocks
import value_pressfiles as press


class ClockTests(unittest.TestCase):
    def test_pairs(self):
        r=dict(contract='N',left=dict(series='N',interest=0,settle=10),right=dict(series='N',interest=10,settle=9))
        x=answers.daily(r)
        self.assertEqual(list(x[:2]),[10.,-1.])
        self.assertEqual(x[4],-1.)
        self.assertAlmostEqual(x[5],np.log(11)*np.log(.9))
        with self.assertRaises(AssertionError):answers.daily(r|dict(contract='P'))

    def test_bins(self):
        ts=np.array([12,18,29]);idx=answers.rows(ts,[18])
        self.assertEqual(idx[0],1)
        x=np.array([[0,np.nan],[np.nan,np.nan],[3,0]])
        ok=answers.check(x,np.array([11,0,28]),np.array([1,-1,3]),ts)
        np.testing.assert_array_equal(ok,[True,False,True])
        with self.assertRaises(AssertionError):answers.check(x,ts,np.arange(3),ts)
        with self.assertRaises(AssertionError):answers.rows(ts,[14])

    def test_pair_missing_one(self):
        x=np.array([[0.,3.,1.],[1.,0.,np.nan],[np.nan,2.,3.]])
        np.testing.assert_equal(gain.joint(x,(2,0)),[[1.,0.],[np.nan,np.nan],[np.nan,np.nan]])

    def test_named_ask(self):
        key='SGX Nikkei futures open interest change versus settlement'
        rules={trace.tokens(key):(1,trace.PAIR)}
        r=lambda k:dict(status=trace.READY,query=k)
        self.assertEqual(trace.match(rules,r(key),r(key),-1,0)[0],1)
        self.assertEqual(trace.match(rules,r(key),r('What is the settlement?'),-1,0)[0],-1)
        self.assertEqual(trace.match(rules,r(key+' last hour'),r(key),-1,0)[1],trace.INTRADAY)

    def test_timing(self):
        a='WPC KXXX 0.01 inch threshold reached next 24 hours'
        r=dict(status=trace.READY,query=a)
        self.assertEqual(trace.match({},r,r,2,0)[0],2)
        self.assertEqual(trace.match({},r,r,2,86400)[1],trace.NEXT)
        self.assertEqual(trace.classify(trace.tokens(a+' probability'),0),trace.UNIT)
        self.assertEqual(trace.classify(trace.tokens('CLISTN rain past 24 hours'),0),trace.TAG)
        self.assertEqual(trace.classify(trace.tokens('WPC threshold reached km'),0),trace.AMBIG)
        self.assertEqual(trace.classify(trace.tokens('SPY minute volume correlation last 30 minutes'),0),trace.AMBIG)

    def test_clock_support(self):
        a=dict(active=np.ones((3,5)),hit=np.ones((3,5)))
        b=dict(active=np.ones((2,5)),hit=np.ones((2,5)))
        first=dict(start=np.array([20,22,24]),times=np.array([10,12,14]))
        last=dict(start=np.array([99,100]),times=np.array([99,100]))
        with patch.object(clocks,'pooled',side_effect=AssertionError):
            count,q,d=clocks.experience(a,b,first,last,clocks.MATCHED)
        np.testing.assert_equal(q,[-1,-1])
        self.assertFalse(count.any())
        self.assertFalse(d['active'].any())
        self.assertTrue(d['seen'].all())


class PressTests(unittest.TestCase):
    def test_html(self):
        u='/monetarypolicy/fomcpresconf20200303.htm'
        n='/mediacenter/files/FOMCpresconf20200303.pdf'
        self.assertTrue(press.eligible(u)and press.eligible(n))
        self.assertFalse(press.eligible(u+'?extra'))
        self.assertFalse(press.eligible(n.replace('2020','2016')))
        hdr=f'<a href="{n}">Transcript (PDF)</a>'
        self.assertEqual(press.links(hdr,u,press.TRANSCRIPT),{'20200303':n})
        self.assertEqual(press.links(hdr.replace('Transcript','Slides'),u,press.TRANSCRIPT),{})
        self.assertEqual(press.links(hdr.replace(n,'https://example.org'+n),u,press.TRANSCRIPT),{})


if __name__=='__main__':unittest.main()
