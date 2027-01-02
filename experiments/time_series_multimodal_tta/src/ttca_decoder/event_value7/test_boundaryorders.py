"""Checks requiring no prediction labels, archived records or accelerators."""
import unittest
import numpy as np
import value_boundaryorders as b
import value_boundaryreader as r
import value_boundaryfactor as f
from value_family import pairs


def choice(j=1,status=b.READY,ok=True):
    return dict(status=status,term=j,action=status,yes=ok,hard=ok,reason='')


def scenario():
    allowed=np.array([1,1,1,1,1,0],bool)
    scores=np.array([[2.,1.],[2.,1.],[2.,1.],[2.,0.],[0.,1.],[2.,1.]])
    questions={i:{k:choice()for k in b.NAMES}for i in range(5)}
    for j in (b.MAIN,b.FACTUAL):
        questions[1][j]=choice(-1,b.IDLE,False)
        questions[2][j]=choice(-1,'invalid',False)
    questions[4][b.MAIN]=choice(ok=False)
    return b.assemble(allowed,questions,scores,scores)


class Before(unittest.TestCase):
    def test_purchased(self):
        q,_,s=scenario()
        np.testing.assert_array_equal(q[r.ASK],[1,-1,-1,-1,-1,-1])
        np.testing.assert_array_equal(q[b.MATCH],[0,-1,-1,-1,-1,-1])
        np.testing.assert_array_equal(q[b.AUTO],[0,0,0,0,1,-1])
        np.testing.assert_array_equal(s,[1,0,0,1,1,0])
        self.assertEqual(q[b.TOGETHER+b.MAIN][4],-1)
        self.assertEqual(q[b.TOGETHER+b.FIRST][4],1)

    def test_stop_is_not_invalid(self):
        q,_,s=scenario()
        np.testing.assert_array_equal(q[b.FALLBACK],[1,0,-1,-1,-1,-1])
        np.testing.assert_array_equal(q[b.ORIGINAL],[1,1,-1,-1,-1,-1])
        np.testing.assert_array_equal(q[b.RAW],[1,-1,-1,1,-1,-1])
        np.testing.assert_array_equal(q[b.FORCE],[1,-1,-1,1,1,-1])

    def test_no_provider(self):
        score=np.empty((5,0))
        q,rows,s=b.assemble(np.zeros(5,bool),{},score,score)
        self.assertEqual(rows,[])
        self.assertFalse(s.any())
        self.assertTrue(all((v<0).all()for v in q.values()))

    def test_direction_specific(self):
        n=b.ENOUGH
        sign=np.tile([-1.,1.,-1.,1.],(n,1))
        active=sign!=0
        active[0,-1]=False
        d=dict(sign=sign,active=active,numerator=sign*[2.,.3,-3.,.9],denominator=np.ones_like(sign))
        a=b.amounts(d)
        np.testing.assert_allclose(a,[[0.,0.],[0.,.3],[1.,0.],[0.,0.]])

    def test_family(self):
        self.assertEqual(pairs(r.effects())[0],(b.BASELINE,b.PRIOR))
        self.assertIn((b.BASELINE,b.ANCHOR+b.MATCH),pairs(r.effects()))
        self.assertEqual(next(f.schedules())[1][0],b.BASELINE)


class Keep(unittest.TestCase):
    def test_missing_and_abstention(self):
        p=np.tile([.51,.49],(3,5,1))
        z=dict(p=p,off=p*0,slope=p*0+1.,pred=p.argmax(-1))
        q=np.array([-1,0,1,0,0])
        table=(np.array([-1,-1,2,3,4]),np.array([-1,0,1,0,0]),
               np.array([[0.,0.],[0.,0.],[-.1,.1],[-.1,.1],[.1,-.1]]))
        scale=np.array([[.7,0.],[0.,0.]])
        v=r.apply(z,q,table,scale,slots=np.ones(5,bool))
        np.testing.assert_array_equal(v['p'][:,[0,1,2,4]],p[:,[0,1,2,4]])
        self.assertTrue(v['asked'].all())
        self.assertTrue(np.all(v['step'][:,3]>0.))
        u=r.apply(z,q,table,scale,forced=True)
        self.assertTrue(np.all(u['step'][:,2:]>0.))
        np.testing.assert_array_equal(u['p'][:,:2],p[:,:2])


if __name__=='__main__':unittest.main()
