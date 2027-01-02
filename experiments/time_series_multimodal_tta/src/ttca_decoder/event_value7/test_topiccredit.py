"""Tests for pre-cutoff feedback, two-stage search and paid exploration."""
import unittest
from unittest.mock import patch
import value_topiccredit as a
import value_topicterms as b
import value_topicbank as c
import value_topicoffer as d
import value_topicmore as e
import value_topiccheck as f
import numpy as np


class Topic(unittest.TestCase):
    def test_split(self):
        z=dict(phase=np.r_[np.zeros(8),np.ones(4)],times=np.array([0,1,1,3,3,4,5,6,7,8,9,10]))
        z['end']=z['times']+1
        x,y=a.split_times(z)
        np.testing.assert_array_equal(np.flatnonzero(x),[0,1,2])
        np.testing.assert_array_equal(np.flatnonzero(y),[3,4,5,6,7])
        self.assertLess(max(z['end'][x]),min(z['times'][y]))

    def test_association(self):
        n=120
        y=np.tile([1,0],n//2);p=np.full((n,2),.5)
        x=np.column_stack((y,1-y,np.ones(n)))
        h,s=a.evidence(x,p,y)
        self.assertGreater(h[0,1],0)
        np.testing.assert_allclose(h[0],-h[1])
        self.assertEqual(s[2],0)
        self.assertAlmostEqual(f.correlation(h[0],h[1]),-1.)
        self.assertEqual(f.correlation([1,1],[2,3]),'')

    def test_topic_no_operator(self):
        for word in ('p>0.9','rain IF precipitation','rain greater than snow','weather 2021','mean higher rainfall'):
            self.assertEqual(a.interpret('news: '+word,['news'])[0],'format')
        self.assertEqual(a.interpret('news: delayed announcement',['reports'])[0],'archive')
        self.assertEqual(a.interpret('news: delayed announcement',['news'])[0],'ready')
        self.assertEqual(a.interpret('stop',[])[0],'stop')

    def test_unrestricted_terms(self):
        self.assertEqual(b.parse('news','Earthquake flood | highway'),('valid',['earthquake','flood'],['highway']))
        self.assertEqual(b.parse('news','flood | flood')[0],'conflict')
        self.assertEqual(b.parse('news','NONE | NONE')[0],'declined')
        self.assertEqual(b.parse('news','heating | cooling demand exports growth')[0],'length')
        self.assertEqual(b.parse('news','heating | rainfall>0')[0],'term')

    def test_numeric_scope(self):
        self.assertEqual(b.parse('reports','wet6 | visibility')[0],'valid')
        self.assertEqual(b.parse('reports','wet6 | age')[0],'field')
        self.assertEqual(b.parse('reports','rain | pressure')[0],'field')
        self.assertEqual(b.parse('reports','pressure')[0],'layout')
        self.assertEqual(b.parse('reports','wet6 | pressure | gust')[0],'layout')

    def test_reward_does_not_reach_writer(self):
        row=dict(t=a.TASKS[0],kind='news',topic='strong storm',a=1,b=0)
        self.assertEqual(b.prompt(row|dict(arm='reward',gain=22)),b.prompt(row|dict(arm='hidden')))
        with self.assertRaises(AssertionError):b.compile_(dict(status='stop'),'rain | snow')

    def test_exploration(self):
        z=dict(t='target',topic='candidate topic',service='news',result='valid')
        self.assertEqual(d.revise(z,{})['source'],d.OLD)
        retry=d.revise(z|dict(result='declined'),{})
        self.assertEqual(retry['source'],d.NEWWORD)
        self.assertEqual(retry['topic'],z['topic'])
        stop=z|dict(result='stop',topic='',slot=1,arm='reward')
        draft=d.revise(stop,{'target':{'1':{'reward':'news: updated weather outlook'}}})
        self.assertEqual(draft['source'],d.NEW)
        self.assertEqual(draft['topic'],'updated weather outlook')

    def test_control(self):
        k='news';tokens=['rainfall','termination','hope','clouds','drizzle']
        v={c.signature(c.ask(k,'precipitation')):np.array([1.,0.])}
        for j,w in enumerate(tokens):v[c.signature(c.describe(k,w))]=np.array([j,0.])
        words,_=c.top(k,tokens,'precipitation',v)
        self.assertEqual(words,tokens[::-1][:4])
        self.assertEqual(c.name(k,'snow'),'news mean @snow')
        self.assertEqual(c.name('outlook','rain'),'outlook mean rain')


if __name__=='__main__':unittest.main()
