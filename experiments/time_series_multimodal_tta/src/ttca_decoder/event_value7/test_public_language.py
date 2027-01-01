import unittest
from unittest.mock import patch
import numpy as np

from value_byline import render,H,DAY
from value_finder import digest_,search,LENGTH,signature
from value_bench import question,TASKS,SPEC,Model,reserve


class TestPublication(unittest.TestCase):
    def test_correct_half_day(self):
        d=dict(spans=[dict(field='QPF 12HR',end=k*H,token=w)for k,w in
                [(0,'8.5'),(9,'.9'),(12,'.2'),(24,'.35'),(36,'5.2')]]+
                [dict(field='RAIN',end=21*H,token='C'),dict(field='SNOW',end=24*H,token='D')])
        text=render(d,0,DAY)
        self.assertIn('0.2',text)
        self.assertIn('0.35',text)
        self.assertIn('rain',text)
        for fragment in ('0.9','8.5','snow','5.2'):
            self.assertNotIn(fragment,text)

    def test_full_body_index(self):
        text='Common and filler. '*260+'Strong squalls in district eight.'
        doc=dict(ts=12,issuer='town',group='official',title='header',cost=1,body=text,
            edition='statement',id='identity',sha=signature(text))
        pool=[('key',doc,digest_(doc))]
        self.assertIsNone(search(pool,('stop','',''),25))
        self.assertIsNone(search(pool,('search','unknown','unmatched'),25))
        r=search(pool,('search','town','squalls'),25)
        self.assertLessEqual(len(r['excerpt']),LENGTH)
        self.assertIn('squalls',r['excerpt'])
        self.assertGreater(r['start'],0)
        with self.assertRaises(AssertionError):search(pool,('search','town','squalls'),12)

    def test_reader_does_not_receive_originating_query(self):
        row=dict(cut=DAY,start=DAY,end=DAY*2,policy='agent',prompt='hidden_question')
        d=dict(ts=1,issuer='agency',headline='testing',excerpt='SECRET_BODY additional text')
        for t in (TASKS[0],TASKS[3]):
            x,n=question(t,row,d,'body')
            h,m=question(t,row,d,'header')
            self.assertEqual(n,m)
            self.assertEqual(n,2*len(SPEC[t]['classes'])+2)
            self.assertNotIn('SECRET_BODY',h)
            self.assertIn('SECRET_BODY',x)
            self.assertIn('agency',h)
            self.assertIn('testing',h)
            self.assertNotIn('hidden_question',x)
            self.assertEqual(question(t,dict(row,policy='automatic'),d,'body'),(x,n))
            self.assertNotEqual(Model.key(h,m),Model.key(x,n))


if __name__=='__main__':
    unittest.main()
