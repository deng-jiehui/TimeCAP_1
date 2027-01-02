import unittest
import numpy as np
import value_countertest as reader
import value_countersplit as topics


def base():
    p=np.array([[.09,.8,.11],[.45,.22,.33],[.55,.25,.2]])
    x=np.stack([p]*3)
    return dict(p=x,off=x*0.,slope=x*0.+1.,pred=x.argmax(-1))


class Split(unittest.TestCase):
    def test_floor(self):
        r=dict(status='format',answer='futures: larger_volume_at_open',kind='futures',
             arm=topics.TRUE,parent='old')
        self.assertEqual(topics.fix(r,[])['topic'],'larger volume at open')
        self.assertIsNone(topics.fix(r,['larger_volume_at_open']))
        self.assertIsNone(topics.fix(r|dict(answer='futures: conditional_threshold'),[]))
        self.assertIsNone(topics.fix(r|dict(status='stop'),[]))


class Read(unittest.TestCase):
    def test_dropped_pair(self):
        z=base()
        p=z['p'][0]
        x=np.array([[.2,0.,-.2],[.2,-.2,0.],[0.,0.,0.]])
        for mode,expected in ((reader.TOP,[0,1,0]),(reader.PAIRWISE,[-1,1,0])):
            np.testing.assert_equal(reader.direction(p,x,mode),expected)
            np.testing.assert_equal(reader.direction(p,x[:,None],mode),np.array(expected)[:,None])

    def test_retain(self):
        z=base()
        q=np.array([0,0,-1]);x=np.zeros((3,3));x[0]=[.2,0.,-.2];x[1]=[.2,-.2,0.]
        hit=q>=0
        u,_=reader.deliver(z,q,x,hit,np.array([[1.,0.]]),reader.PAIRWISE)
        np.testing.assert_equal(u['p'][:,1:],z['p'][:,1:])
        self.assertTrue((u['p'][:,0]!=z['p'][:,0]).any())
        w,_=reader.deliver(z,q,x,hit,np.array([[1.,0.]]),reader.TOP)
        np.testing.assert_equal(w['p'],z['p'])

    def test_both_required(self):
        r=np.random.default_rng(reader.SEED)
        y=np.arange(200)%2
        p=np.full((200,2),.5)
        x=r.normal(size=(200,2))+y[:,None]
        extra=np.array([[1.,np.nan],[np.nan,np.nan],[1.,1.]])
        spec=[dict(idx=[0,1],a=0,b=1,sign=[1,1])]
        a=reader.update(p,y,x,p[:3],extra,spec)
        np.testing.assert_equal(a['known'][:,0],[1,0,2])
        np.testing.assert_equal(a['hit'][:,0],[False,False,True])
        np.testing.assert_equal(a['shift'][:2],0.)

    def test_mask(self):
        z=base();q=np.array([0,0,-1])
        g=dict(seen=np.array([[True],[False],[False]]),x=np.zeros((3,1,3)))
        g.update(ready=g['seen'],bill=g['seen'].astype(int),known=g['seen']*2,latest=g['seen']*10)
        g['x'][0,0]=[-.2,0.,.2]
        u,a,_=reader.probe(z,q,g,np.ones((1,2)),reader.PAIRWISE,reader.REDACT)
        np.testing.assert_equal(u['p'],z['p'])
        self.assertEqual([a[m]for m in ('untaken','failed','no_signal','paid','words')],[1,1,1,2,4])


if __name__=='__main__':unittest.main()
