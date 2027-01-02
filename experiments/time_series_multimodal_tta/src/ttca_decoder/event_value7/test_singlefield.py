"""Single-reading counterfactual supervision and exact-date comparisons."""
import unittest
import numpy as np
import value_singletest as test
import value_singlewriter as query
import value_singlelesson as lesson
import value_topicprobe as signed


class One(unittest.TestCase):
    def random(self,n=100,m=3):
        rng=np.random.default_rng(lesson.SEED)
        p=rng.dirichlet(np.ones(3),size=n+10)
        y=rng.integers(3,size=n)
        x=rng.normal(size=(n+10,m))
        x[1:5,0]=np.nan
        return p[:n],y,x[:n],p[n:],x[n:]

    def test_old_single_direction(self):
        p,y,a,q,b=self.random()
        ids=[dict(a=v,b=w,idx=j,sign=sign)for v,w in test.pairs(3)for j in range(3)for sign in (-1,1)]
        r=test.predictions(p,y,a,q,b,ids)
        old=signed.update(p,y,a,q,b,[row|dict(idx=[row['idx']],sign=[row['sign']])for row in ids])
        np.testing.assert_allclose(r['shift'],old['shift'],atol=1.e-13)
        np.testing.assert_equal(r['hit'],old['hit'])
        np.testing.assert_equal(r['shift'][:,::2]*r['shift'][:,1::2],0.)

    def test_same_shot(self):
        x=self.random()
        a=lesson.components(*x)
        y=list(x)
        y[-1]=x[-1].copy()
        y[-1][1:]*=-1000
        b=lesson.components(*y)
        np.testing.assert_equal(a['contrast'][0],b['contrast'][0])
        np.testing.assert_equal(a['beta'],b['beta'])

    def test_missing(self):
        p,y,a,q,b=self.random()
        a[:,:1]=0.
        b[0]=np.nan
        c=test.predictions(p,y,a,q,b,[dict(idx=j,sign=1,a=0,b=1)for j in range(3)])
        self.assertTrue(c['known'][1:,0].all())
        self.assertFalse(c['hit'][:,0].any())
        self.assertFalse(c['known'][0].any())
        np.testing.assert_equal(c['shift'][0],0.)

    def test_open(self):
        self.assertEqual(query.parse('+rainstorms',test.PAPER,[]),('valid','rainstorms',1))
        self.assertEqual(query.parse('-cold',test.POINT,['cold']),('valid','cold',-1))
        for s in ('-cold +warm','-cold -cold','hot','-cold times warm','-cloud'):
            self.assertNotEqual(query.parse(s,test.POINT,['cold'])[0],'valid')

    def test_right_not_to_buy(self):
        options={k:[0]for k in test.POOL}
        x=np.array([[.1,-1.],[.3,.5],[-1.,.4],[.0,.0]])
        options[test.WIDE]=[1]
        h=[dict(kind='s',a=0,b=1)]*2
        u=test.value_singleorders.decisions(dict(options=options,ids=h,matched={k:{'0':1}for k in test.CROSS}),
                     np.array([1,0,1,1],bool),x,x)
        np.testing.assert_equal(u[test.EFFORT],[0,-1,-1,-1])
        np.testing.assert_equal(u[test.BEST],[1,-1,-1,-1])
        np.testing.assert_equal(u[test.CONSERVE],[-1,-1,-1,-1])
        np.testing.assert_equal(u[test.WIDE],[-1,-1,1,-1])


if __name__=='__main__':unittest.main()
