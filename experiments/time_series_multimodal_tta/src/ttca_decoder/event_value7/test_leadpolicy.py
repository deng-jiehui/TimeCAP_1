import unittest
from value_leadpolicy import candidate,ANY,AUTO,INC,SUBJECT,RELATED,np
from value_leadcourse import split,lesson,LEARN,FALSE,CONTROL
from value_leadindex import literal,ID,WINDOW
from unittest.mock import patch

class EarlierFeedback(unittest.TestCase):
    def test_cut(self):
        z=dict(times=np.array([1,2,3,4,5,5,6,7,8,9]))
        left,right=split(z,np.array([2,3,4,5,6,6,7,8,9,10]))
        self.assertEqual(left.tolist(),[0,1,2])
        self.assertEqual(right.tolist(),[4,5,6,7,8,9])

    def test_price(self):
        d=dict(n=4,m=3,cost=np.array([3,2,2]),score=np.array([[1.,2.,0.],[4.,3.,1.],[0.,0.,0.],[1.,1.,1.]]))
        delivery=candidate(d,AUTO,ANY,requested=np.array([3,2,2,0]))
        self.assertEqual(delivery['index'].tolist(),[0,1,1,-1])
        self.assertEqual(delivery['good'].tolist(),[True,True,False,False])
        self.assertEqual(delivery['pay'].tolist(),[3,2,2,0])
        d['new']=np.array([False,True,False])
        self.assertEqual(candidate(d,INC,ANY)['index'].tolist(),[0,0,-1,0])

    def test_hypothesis(self):
        r=dict(variant=SUBJECT,action='search',prior=1,side=0,matches=[
          dict(index=1,possible=0,direct=0),dict(index=0,possible=1,direct=0)])
        p=np.array([[.45,.55],[.2,.8],[.6,.4]])
        d=dict(n=3,m=2,cost=np.array([1,2]),score=np.array([[1.,10.],[0.,2.],[1.,9.]]),
               q=[r],first=np.argmax(p,1),p=p)
        self.assertEqual(candidate(d,SUBJECT,RELATED)['index'].tolist(),[0,-1,-1])
        self.assertEqual(candidate(d,SUBJECT,RELATED,hard=True)['index'].tolist(),[0,0,-1])

    def test_id(self):
        tags=['KNYC 60 minutes','KNYC 3 minutes','KIAH 60 minutes']
        merged=' '.join(tags)
        def filter_(q):
            return literal(q,tags,set(ID.findall(merged)),set(WINDOW.findall(merged))).tolist()
        self.assertEqual(filter_('KNYC in 3 mins'),[False,True,False])
        self.assertEqual(filter_('KIAH KNYC'),[False]*3)
        self.assertEqual(filter_('site:example.com rain'),[False]*3)
