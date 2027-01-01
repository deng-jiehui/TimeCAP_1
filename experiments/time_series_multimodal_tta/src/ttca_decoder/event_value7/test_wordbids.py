"""The search stage must have decisions even without any current answer."""
import unittest
import numpy as np
from value_wordbids import (TOLD,BLIND,TOPIC,TRANSLATED,SINGLE,WEIGHED,DYNAMIC,selection_,
    LITERAL,eliminate,ATTEMPT,designs,BASE)


class Before(unittest.TestCase):
    def setUp(self):
        self.h=dict(cases=[dict(way=TOLD,side=0,address=1,subject=0,language=1),
                           dict(way=TOLD,side=1,address=3,subject=2,language=-1)])
        self.meta={'p':np.full((3,2),.5),DYNAMIC:np.array([[.1,.7,.2],[.9,.4,1.],[0.,0.,0.]])}

    def test_no_answers_yet(self):
        x,addr,q=selection_(self.h,self.meta)
        self.assertEqual(x.tolist(),[1,2,-1])
        self.assertEqual(q.tolist(),[.7,1.,0.])
        self.assertEqual(selection_(self.h,self.meta,version=SINGLE)[0].tolist(),[1,0,-1])
        self.assertEqual(selection_(self.h,self.meta,version=TOPIC)[0].tolist(),[2,2,-1])

    def test_stop_without_eligible_query(self):
        self.assertTrue((selection_(self.h,self.meta,way=LITERAL,gate=False)[0]<0).all())
        self.assertEqual(selection_(self.h,self.meta,gate=False)[0][-1],0)
        self.assertEqual(len(list(designs())),len(dict(designs())))
        self.assertIn(ATTEMPT,dict(designs()))
        self.assertNotIn(BASE,dict(designs()))
