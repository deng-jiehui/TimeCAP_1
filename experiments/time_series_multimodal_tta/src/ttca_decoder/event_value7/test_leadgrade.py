import unittest
from value_leadgrade import plan_choice,AUTO,LEARN,STAGE,PRE,PAIRED,PHRASING,np
from value_leadproof import check,AGENT,LEX,JUDGE


class Foreground(unittest.TestCase):
    def test_object(self):
        item=dict(matches=['30','minutes','close'],identifiers=[])
        self.assertFalse(check('different',item,AGENT))
        self.assertTrue(check('direct',item,JUDGE))
        self.assertFalse(check('direct',item,AGENT))
        item['identifiers']=['KNYC']
        self.assertFalse(check('time',item,AGENT))
        self.assertTrue(check('direct',item,AGENT))
        self.assertFalse(check('uncertain',item,AGENT))
        self.assertTrue(check('different',item,LEX))

    def test_interventions(self):
        base=dict(lesson=0,origin=0,other=1,group=LEARN,status='search')
        words=[base|dict(found=[dict(index=i)],version=k)for i,k in enumerate(PHRASING)]
        score=np.array([[.1,.2],[0,.5],[.9,.9]])
        d=dict(n=3,m=2,words=words,first=np.array([0,0,1]),prob=np.ones((3,2))*.5,cost=np.array([1,4]),
               score=score,initial=np.zeros_like(score))
        self.assertEqual(plan_choice(d,LEARN,PHRASING[1])['index'].tolist(),[1,1,-1])
        self.assertEqual(plan_choice(d,LEARN,PHRASING[0])['index'].tolist(),[0,-1,-1])
        self.assertEqual(plan_choice(d,LEARN,PAIRED)['index'].tolist(),[1,1,-1])
        self.assertEqual(plan_choice(d,LEARN,PAIRED,test=PRE)['index'].tolist(),[-1,-1,-1])
        self.assertEqual(plan_choice(d,AUTO,pay=np.array([4,1,0]))['index'].tolist(),[1,0,-1])
