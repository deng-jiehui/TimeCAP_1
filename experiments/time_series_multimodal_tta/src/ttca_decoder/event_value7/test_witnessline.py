"""Offline checks for the same-report intervention and ranking inputs."""
import unittest
from unittest.mock import patch
from value_witnessline import (np,Counter,REMOVED,BODY,COVER,TITLE,LENGTH,SENTENCE,deletion,unpack,
      validate_values)
from value_directquote import query_matrix,active,scores
from value_quotationaudit import excerpt
import value_witnessline,value_quotationaudit


class QuoteTests(unittest.TestCase):
    def test_span(self):
        text='HI weather Lo'
        self.assertEqual(deletion(text,3,10,BODY),text)
        self.assertEqual(deletion(text,3,10,SENTENCE),'weather')
        self.assertEqual(deletion(text,3,10,TITLE),'')
        self.assertEqual(deletion(text,3,10,COVER),'HI '+REMOVED+' Lo')
        self.assertIsNone(deletion(text,3,10,LENGTH))
        with self.assertRaises(AssertionError):deletion(text,-1,3,COVER)

    def test_distinct_deletion(self):
        msg='123456789abcd'
        for i in range(len(msg)):
            for j in range(i+1,len(msg)+1):
                k=j-i
                v=deletion(msg,i,j,LENGTH)
                if k*2>len(msg):self.assertIsNone(v);continue
                literal=v.replace(REMOVED,'')
                self.assertEqual(len(literal),len(msg)-k)
                self.assertIn(msg[i:j],literal)
                self.assertEqual(literal,''.join(x for x in msg if x in literal))

    def test_excerpt(self):
        self.assertIsNone(excerpt(-1))
        with patch.multiple(value_quotationaudit,retrieve=lambda j:('title','A hit B',2,5),segment=lambda j:'hit'):
            self.assertEqual(excerpt(4),('hit','A hit B','A '+REMOVED+' B'))

    def test_single_opportunity(self):
        db={'col':dict(a=0,b=1,c=2),'begin':np.array([0,2,2,5,6])}
        sel,ids=active(np.array([1,2,3]),db)
        self.assertListEqual(ids.tolist(),[2,3,4,5])
        self.assertListEqual(sel.tolist(),[2,3])
        ix,projection=query_matrix([dict(words=['b','b','d']),dict(words=[]),dict(words=['a','b'])],db)
        np.testing.assert_array_equal(ix,[0,1])
        np.testing.assert_array_equal(projection,[[0,0,1],[1,0,1]])
        rank,hits,_=scores(np.array([[1,2],[1,2]]),projection,np.array([8,8]),np.array([1,86400]))
        self.assertGreater(rank[0,0],rank[1,0])
        self.assertEqual(hits[0,2],2.)
        np.testing.assert_array_equal(rank[:,1],0.)

    def test_multiple_same_hit(self):
        result=dict(answers={'job':[.2,.45,.35]},indices={'test':[[0,6,'job']]})
        q=np.array([[-1,6,6]])
        with patch.object(value_witnessline,'SPEC',{'test':{'classes':['x','y']}}):
            def read(*a):return result
            def get(*a):return [],dict(segment=q)
            probs,ok=unpack('test','cal',BODY,read,get)
            np.testing.assert_array_equal(ok,[[False,True,True]])
            np.testing.assert_array_equal(probs,[[[0.,0.,1.],[.2,.45,.35],[.2,.45,.35]]])
            q[0,0]=7
            with self.assertRaises(AssertionError):unpack('test','cal',BODY,read,get)
            probs,ok=unpack('test','cal',LENGTH,read,get)
            self.assertFalse(ok[0,0])

    def test_checksum(self):
        validate_values({'k':('text',3)},{'k':[.2,.1,.7]})
        for bad in ({'x':[.2,.1,.7]},{'k':[.2,.1]},{'k':[.2,.1,.1]},{'k':[.2,-.1,.9]}):
            with self.assertRaises(AssertionError):validate_values({'k':('text',3)},bad)
