"""Claim verification is separate from prediction and nomination."""
import unittest
import numpy as np
from unittest.mock import patch
from value_proposition import parse,AUTHORED,WHAT,RAW,SHAM,COLD,MISTAKE,SYMBOL,label,MECHANICAL
from value_factfinder import statement
from value_conditionedvoice import (VISIBLE,TONE,PROPOSITION,BODY,values,accept,NOHOLD,apply,MAXIMUM)
from value_facttrade import columns,substitute,ROBOT,PERSON,CLAIM
import value_conditionedvoice


class Text(unittest.TestCase):
    def test_date_or_value(self):
        for s in ('First new claim 2019','on Monday action likely','the return was $25','growth at 2.1%'):
            self.assertEqual(parse(s)['status'],'dated')
        self.assertEqual(parse('The S&P 500 fell')['status'],SYMBOL)
        self.assertEqual(parse('The price rose\nnothing else')['status'],'invalid')
        self.assertEqual(parse('STOP')['status'],'stop')

    def test_order(self):
        r=parse('The net balance fell')
        a=label(AUTHORED,r,'recent balance decline')
        b=label(WHAT,r,'recent balance decline')
        self.assertEqual(a['fact'],b['fact'])
        self.assertNotEqual(a['words'],b['words'])
        self.assertEqual(label(AUTHORED,parse('STOP'),'falling net balance')['status'],'stop')
        self.assertEqual(label(AUTHORED,r,'STOP')['status'],'stop')

    def test_blind(self):
        text,k=statement('turbulence increased','source',1483236000,'headline','actual body')
        self.assertEqual(k,3)
        self.assertIn('turbulence increased',text)
        self.assertIn('actual body',text)
        self.assertNotIn('trading session',text)
        self.assertNotIn('agent',text)
        self.assertNotIn('baseline',text)

    def test_intervention(self):
        def q(slot,arm,form,accept=True):
            return dict(topic=slot,arm=arm,form=form,status=SYMBOL if accept else 'stop')
        requests=[q('one',MISTAKE,AUTHORED),q('one',MISTAKE,WHAT),q('one',MISTAKE,RAW),
          q('two',MISTAKE,AUTHORED),q('two',MISTAKE,WHAT,False),q('two',SHAM,AUTHORED),
          q('one',MISTAKE,MECHANICAL),q('one',COLD,WHAT)]
        choices=columns(PROPOSITION,requests)
        self.assertEqual(choices[PERSON],[0,3])
        self.assertEqual(choices[ROBOT],[2,6])
        np.testing.assert_array_equal(substitute(requests,choices[CLAIM],np.array([0,3,-1])),[1,-1,-1])


class Learning(unittest.TestCase):
    def test_missing_cannot_update(self):
        rng=np.random.default_rng(26)
        y=np.arange(160)%2
        x=(2.*y[:,None]-1.)+rng.normal(0,.25,(160,3))
        p=np.full((160,2),.5)
        out=apply(p,y,x,p[:3],np.array([[1.,-1.,np.nan],[1.,np.nan,-1.],[np.nan]*3]))
        np.testing.assert_array_equal(out[2],0.)
        np.testing.assert_array_equal(out[0,2],0.)
        self.assertLessEqual(np.abs(out).max(),MAXIMUM)
        self.assertGreater(out[0,0,1],0.)
        self.assertLess(out[0,1,1],0.)

    def test_unvoiced(self):
        actual=np.array([[[.7,.2,.1],[.02,.01,.97],[0.,0.,1.]]])
        ok=np.array([[True,True,False]])
        with patch.object(value_conditionedvoice,'substantiated',return_value=(actual,ok)):
            value_conditionedvoice.account.cache_clear()
            x,h=values(PROPOSITION,'invented','cal',VISIBLE,BODY)
            y,h=values(PROPOSITION,'invented','cal',TONE,BODY)
            np.testing.assert_array_equal(h,ok)
            self.assertAlmostEqual(x[0,0],.5)
            self.assertTrue(np.isnan(x[0,1]))
            self.assertAlmostEqual(y[0,1],.01)
            self.assertTrue(np.isnan(y[0,2]))
            value_conditionedvoice.account.cache_clear()

    def test_rejection(self):
        p=np.broadcast_to([.6,.4],(3,3,2)).copy()
        z=dict(p=p,pred=p.argmax(-1),slope=np.ones_like(p),off=np.zeros_like(p))
        idx=np.array([0,-1,0]);d=np.tile([-.4,.4],(3,1,1))
        observed=np.array([[True],[True],[False]])
        h=dict(allow=np.array([[False],[False]]))
        forced=accept(z,idx,observed,d,h,NOHOLD)
        prudent=accept(z,idx,observed,d,h)
        np.testing.assert_array_equal(prudent['p'],p)
        np.testing.assert_array_equal(forced['p'][:,1:],p[:,1:])
        np.testing.assert_array_equal(forced['pred'][:,0],1)
        self.assertEqual(int(prudent['asked'][0].sum()),2)
