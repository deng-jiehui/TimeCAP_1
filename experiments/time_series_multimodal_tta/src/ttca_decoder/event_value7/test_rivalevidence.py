"""Regression tests for a single balanced search across the two possible outcomes."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
import value_claimparse as p
import value_claimdraft as d
import value_claimedit as e
import value_claimread as r
import value_claimtrial as t
import value_dispatchdesk as g


class Rival(TestCase):
    def test_index(self):
        terms,fields=g.article('oil opec',
             [('Iraq','Oil','Texas','',19,4,-7.,1.,False),('Oil','US','','',4,1,2.,3.,True)])
        self.assertEqual(dict(terms)['oil'],3)
        self.assertEqual(dict(terms)['fight'],4)
        self.assertEqual(dict(terms)['opec'],1)
        self.assertEqual(fields,[2,2.,-2.5,.5,.5,.5])

    def test_single(self):
        q=['oil','iraq','saudi'];v=['peace','easing','supply']
        self.assertEqual(d.screen('oil iraq saudi | peace easing supply'),('ok',[q,v]))
        self.assertEqual(d.screen('oil | peace')[0],'invalid')
        self.assertEqual(p.parse_pair('oil | peace'),('balanced',[['oil'],['peace']]))
        self.assertEqual(p.parse_pair('oil iraq | peace'),('trimmed',[['oil'],['peace']]))
        self.assertEqual(p.parse_pair('STOP'),('stop',[]))
        self.assertEqual(p.parse_pair('oil | oil')[0],'overlap')
        self.assertEqual(p.parse_pair('oil | no oil')[0],'invalid')
        self.assertEqual(p.parse_pair('oil | gas | coal')[0],'malformed')

    def test_unequal(self):
        with self.assertRaises(AssertionError):p.identity([['oil'],['peace','supply']])
        self.assertEqual(p.size([]),0)
        self.assertEqual(p.short([['a'],['b']],0),[])

    def test_once(self):
        x=csr_matrix(np.array([[3,0,0,0],[0,1,4,0],[1,1,2,0],[0,0,4,0],[0,0,0,0]],np.int16))
        w={'a':0,'b':1,'c':2,'d':3}
        mm=csr_matrix([[1,1,0,0,0],[0,0,1,1,0],[0,0,0,0,1]])
        v=[(('a','b'),('c','d'))]
        with patch.object(r,'key',p.identity):
            d0=r.readings(mm,w,x.tocsc(),v)
            u=r.readings(mm,w,x.tocsc(),v,mask=1)
        self.assertEqual(d0['neutral'].ravel().tolist(),[1,0,0])
        self.assertEqual(d0['both'].ravel().tolist(),[1,1,0])
        self.assertEqual(d0['positive'].ravel().tolist(),[1,1,0])
        self.assertEqual(d0['negative'].ravel().tolist(),[0,1,0])
        self.assertEqual(u['positive'].ravel().tolist(),[2,1,0])

    def test_distinguish(self):
        u=dict(positive=np.array([[[1,0]],[[0,1]]]),negative=np.array([[[0,1]],[[0,0]]]),
              neutral=np.array([[[0,0]],[[1,0]]]),both=np.zeros((2,1,2),int),stamp=np.ones((2,2),int),
              count=np.ones((2,2),int)*10)
        x=r.convert(u,'balance');y=r.convert(u,'presence')
        self.assertTrue(x['reading'][0,0,1]<0<x['reading'][0,0,0])
        self.assertFalse(x['raw'][1,0,0])
        self.assertTrue(y['raw'][1,0,0])
        with patch.object(r,'rooms',return_value=('local',r.WIRE)):
            self.assertFalse(r.convert(u,'record_only')['raw'][:,:,-1].any())
            self.assertFalse(r.convert(u,'event_only')['raw'][:,:,0].any())

    def test_feedback(self):
        v=dict(pair=[['rise'],['fall']],visible=5,n=11,gain=.11,net=1.)
        self.assertIn('+10.000',e.evidence(v,e.PAID))
        self.assertIn('-10.000',e.evidence(v,e.MOVED))
        self.assertNotIn('10.000',e.evidence(v,e.HIDDEN))
        self.assertIn('5/11',e.evidence(v,e.HIDDEN))

    def test_controls(self):
        self.assertEqual(len(set(t.ARMS)),len(t.ARMS))
        self.assertEqual({i for q in t.primary()+t.further()for i in q.split(',')}-set(t.ARMS)-set(t.BASES),set())
        self.assertTrue(set(t.COMPARABLE)<=set(t.ARMS))
        self.assertTrue({t.FORCE,t.ALWAYS,t.REDACT,t.OVERRIDE,t.LIMITED,t.LIMIT_AUTO}<=set(t.ARMS))


if __name__=='__main__':
    import unittest
    unittest.main()
