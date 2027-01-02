import unittest
import numpy as np
from unittest.mock import patch
import value_acceptance as a
import value_contraststore as b
import value_postfit as f


class Adoption(unittest.TestCase):
    def test_reward(self):
        h=np.array([[.6,.4],[.7,.3]])
        x=np.array([[.2,.8],[.7,.3]])
        gain,net=a.reward(h,x,x.argmax(1),h.argmax(1),1)
        self.assertAlmostEqual(gain,.16)
        self.assertAlmostEqual(net,.5)
        self.assertEqual(a.reward(h,h,h.argmax(1),h.argmax(1),0),(0.,0.))

    def test_visible(self):
        r=dict(t='T',id='u',time=10,j=1,request='REQUEST',content='ART')
        u=dict(id='u',j=1,at=5,age=1.,measurement=123.5,baseline=[.4,.6],alternate=[.5,.5],
               votes=[1,2],new_votes=[2,1],fraction=.1)
        with patch.object(a,'SPEC',dict(T={'classes':['YES','NO']})):
            full=list(a.prompt(u,r,a.MAIN,['PREFIX']))
            short=list(a.prompt(u,r,a.SHORT,['PREFIX']))
            self.assertIn('A. Apply',full[0])
            self.assertIn('B. Apply',full[1])
            self.assertIn('A. Keep',short[1])
            self.assertIn('50.00%',short[1])
            for word in ('123.5','REQUEST','ART'):
                self.assertTrue(all(word in x for x in full))
                self.assertTrue(all(word not in x for x in short))
            self.assertEqual(full,list(a.prompt(u|dict(gain='unseen'),r|dict(y=1),a.MAIN,['PREFIX'])))
            with self.assertRaises(AssertionError):list(a.prompt(u|dict(at=10),r,a.MAIN,[]))

    def test_time_and_absence(self):
        g=dict(id='x',through=2,i=0,j=0,time=5,t='name')
        z=dict(ids=['x'],times=[5])
        raw=z|dict(offset=[0],source=np.array([[0]]),available=np.array([[6]]),x=np.array([[2.]]))
        v=[g,a.CLOSE,z,raw,np.array([[[1.,0.]]]),np.array([[True]]),None,[dict(unit=0,source=0)],0]
        with self.assertRaises(AssertionError):a.record(*v)
        v[5][0,0]=False
        self.assertIsNone(a.record(*v))
        v[5][0,0]=True
        v[4][:]=0.
        self.assertIsNone(a.record(*v))

    def test_ridge(self):
        x=np.array([[1.,.3],[1.,.5],[1.,.6]])
        y=np.array([0.,0.,1.])
        v=a.ridge(x,y,np.ones(3),x)
        self.assertTrue(np.all(np.isfinite(v)))
        self.assertTrue(v[-1]>v[0])

    def test_share(self):
        g={a.TRAIN:[('a','b'),('a','c')],a.CLOSE:[('b','a')]}
        order,indices=b.indices(g)
        self.assertEqual(len(order),3)
        self.assertEqual(indices[a.CLOSE][0],indices[a.TRAIN][0][::-1])
        self.assertTrue(set(f.NAMES.values()).isdisjoint(b.value_actionencode.MODES))


if __name__=='__main__':unittest.main()
