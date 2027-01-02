"""Check temporal exclusion, topic/phrase separation and equality of the common blind reader."""
from unittest import TestCase
import numpy as np
import value_daydraft as ask
import value_daylookup as find
import value_dayanswer as rate


class Draft(TestCase):
    def test_parse(self):
        self.assertEqual(ask.decode('STOP'),('stop','',''))
        for s in ['single','trend | flux | gap','today | STOP','topic | 2020 US markets']:
            self.assertNotEqual(ask.decode(s)[0],'ok')
        self.assertEqual(ask.decode('same word | same word')[0],'copy')
        self.assertEqual(ask.decode('Risk | Spreads widen.'),('ok','Risk','Spreads widen'))

    def test_arms(self):
        v=dict(status='ok',topic='Local alert',phrase='specific advisory')
        t=ask.TASKS[0]
        a=find.written(t,v)
        self.assertIn(v['topic'],a[find.WHOLE])
        self.assertIn(v['phrase'],a[find.WHOLE])
        self.assertNotIn(v['topic'],a[find.CLAUSE])
        self.assertNotIn(v['phrase'],a[find.THEME])
        self.assertFalse(any(find.written(t,dict(status='format')).values()))

    def test_lexical_inputs(self):
        a=dict(summary=np.array(['Recent observation']),fields=['feed'],a=[1],b=[0],p=np.array([[[.6,.4]]]*3))
        t=ask.TASKS[0]
        question=' '.join(ask.context(t,a,0))
        self.assertEqual(question,' '.join(ask.context(t,a|dict(y=np.array([1])),0)))
        self.assertIn('Recent observation',question)
        self.assertNotIn('Recent observation',find.routine(t,a,0)[find.FIXED])

    def test_matrix(self):
        ix,v=find.highest(np.array([[1.,0.],[.7,.05],[1.,0.]]),np.eye(2))
        np.testing.assert_equal(ix,[0,1])
        np.testing.assert_allclose(v,[1.,.05])

    def test_phrases(self):
        q={'one':dict(work=[dict(first='test',other=''),dict(first='test')])}
        self.assertEqual(find.phrases(q),['test'])


class Answer(TestCase):
    def setUp(self):
        n=80
        x=np.arange(n)%2
        self.z=dict(p=np.full((3,n,2),.5),y=x,end=np.arange(n)+10,times=np.arange(n)+5)
        r=np.eye(6)[2*x][:,None]
        self.h=dict(rating=r,key=np.full((n,1),'a'),stamp=np.ones((n,1)))
        self.q=dict(p=np.full((3,2,2),.5),times=np.array([100,101]))
        self.table=dict(rating=np.eye(6)[[0,2]][:,None],key=np.full((2,1),'abc'),stamp=np.full((2,1),99))

    def test_ignore(self):
        a=np.eye(6)[[0,1,4,5]][:,None]
        raw,r=rate.collapse(a,rate.BLIND)
        np.testing.assert_equal(r['direct'][:,0],[True,True,False,False])
        np.testing.assert_equal(r['outside'][:,0],[False,False,False,True])
        np.testing.assert_allclose(raw[0],2*raw[1])
        np.testing.assert_equal(raw[2:],0.)
        np.testing.assert_allclose(raw.sum(-1),0.,atol=1.e-9)

    def test_weight(self):
        x=np.array([['a','b','a'],['','','b'],['','','']])
        np.testing.assert_allclose(rate.exposure(x),[[.5,.5,0.],[0.,0.,1.],[0.,0.,0.]])

    def test_shared(self):
        f=rate.learn(self.z,self.h);g=rate.learn(self.z,rate.merge(self.h,self.h))
        self.assertAlmostEqual(f['slope'],g['slope'])
        self.assertGreater(f['slope'],0)
        y=rate.apply(self.q,self.table,f)
        self.assertGreater(y['shift'][0,0,0],0)
        self.assertGreater(y['shift'][1,0,1],0)
        self.assertLessEqual(abs(y['shift']).max(),rate.MAXIMUM)
        np.testing.assert_allclose(y['shift'].sum(-1),0.,atol=1.e-9)

    def test_no_inversion(self):
        z=self.z|dict(y=1-self.z['y'])
        self.assertEqual(rate.learn(z,self.h)['slope'],0.)

    def test_invalid(self):
        f=rate.learn(self.z,self.h)
        mask=self.table|dict(rating=np.eye(6)[[4,5]][:,None])
        np.testing.assert_equal(rate.apply(self.q,mask,f)['shift'],0.)
        mask=self.table|dict(rating=self.table['rating']*0.)
        np.testing.assert_equal(rate.apply(self.q,mask,f)['shift'],0.)

    def test_late(self):
        f=rate.learn(self.z,self.h)
        with self.assertRaises(AssertionError):rate.apply(self.q,self.table,f|dict(end=100))
        with self.assertRaises(AssertionError):
            rate.apply(self.q,self.table|dict(stamp=np.full((2,1),100)),f)

    def test_empty(self):
        h=self.h|dict(rating=np.zeros_like(self.h['rating']),key=np.full_like(self.h['key'],''))
        f=rate.learn(self.z,h)
        self.assertEqual(f['periods'],0)
        np.testing.assert_equal(rate.apply(self.q,self.table,f)['shift'],0.)


if __name__=='__main__':
    import unittest
    unittest.main()
