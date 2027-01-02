"""Outcome signs and prompt allocation across the blinded prompts."""
import unittest
import numpy as np
import value_incrementevolve as e


class Revision(unittest.TestCase):
    def test_sign(self):
        r=[dict(hit=1,gain=.25,net=1),dict(hit=0,gain=0.,net=0.)]
        w=np.array([.5,1.5])
        public=e.value(r,w,1)
        hidden=e.value(r,w,0)
        reverse=e.value(r,w,-1)
        self.assertIn('net fixes +1.00',public)
        self.assertIn('net fixes -1.00',reverse)
        self.assertIn('net fixes -0.50',reverse)
        self.assertNotIn('gain',hidden)
        self.assertTrue(reverse.startswith(hidden))
        self.assertTrue(public.startswith(hidden))

    def test_assignment(self):
        full={'t':{'1':{'a':'question','b':'repeated'},'2':{'a':'again','b':'repeated'}}}
        a,b=e.split(full)
        left,right=[set(e.request(q)[0])for q in (a,b)]
        self.assertFalse(left&right)
        self.assertEqual(left|right,set(e.request(full)[0]))
        for k,v in full['t'].items():self.assertEqual(a['t'][k]|b['t'][k],v)

    def test_omit(self):
        r=dict(intro=[],earlier={k:dict(query='',mapped='unavailable',status=e.IDLE)for k in e.STEPS},
           experience={q:{k:'common'for k in e.STEPS}for q in e.ASSIGNMENTS},
           options=[dict(subject='wind',returns=[dict(brier=1.4,net=1.)])])
        text=e.lesson(r,e.HIDDEN)
        self.assertIn('wind',text)
        self.assertIn('STOP',text)
        self.assertNotIn('1.40',text)
        self.assertIn('+1.40',e.lesson(r,e.FACTUAL))
        self.assertIn('-1.40',e.lesson(r,e.BACKWARD))


if __name__=='__main__':unittest.main()
