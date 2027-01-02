import unittest
from value_wireaccess import (np,DAY,requests,singles,release,load,REDACT,LAGGED,ABSENT,NEW,
       ask_union,alternatives,WIDE,FIX,IDENT,DAY_AUTO)


class PurchasedOnly(unittest.TestCase):
    def setUp(self):
        time=np.arange(1,14)*DAY
        x=np.column_stack([time+i for i in range(3)]).astype(float)
        a=np.ones_like(x,int);a[:,1]=2
        self.archive=dict(time=time,kind=np.array(['one',NEW,'two']),x=x,
             bill=a,row=a,other=a,when=x.astype(int)-60)
        self.forms=np.array([[0,-1],[1,-1],[2,-1],[0,1],[0,2],[1,2],[2,1]])
        self.link=np.array([0,1,2,0,0,1,2])
        self.i=np.arange(8,12)
        self.plan=np.array([-1,2,3,3])

    def test_masking(self):
        ticket=requests(self.plan,self.forms)
        u=load(self.archive,self.i,ticket)
        b=load(self.archive,self.i,ticket,REDACT)
        self.assertFalse(np.isfinite(b['x']).any())
        np.testing.assert_equal(u['bill'],b['bill'])
        self.assertFalse(u['seen'][0].any())
        self.assertFalse(u['seen'][1,1])
        self.assertEqual(u['x'][2,0],11*DAY)
        a=load(self.archive,self.i,ticket,ABSENT)
        np.testing.assert_equal(a['x'][:,0],u['x'][:,0])
        self.assertFalse(np.isfinite(a['x'][:,1]).any())
        d=load(self.archive,self.i,ticket,LAGGED)
        np.testing.assert_equal(d['x'][:,0],u['x'][:,0])
        self.assertEqual(d['x'][2,1],u['x'][2,1]-7*DAY)

    def test_delayed_second(self):
        first=singles(self.plan,self.link)
        cols,paid,issued,x=ask_union(self.archive,self.i,self.forms,[first,first])
        self.assertNotIn(1,cols)
        self.assertEqual(paid.sum(),3)
        self.assertEqual(issued.sum(),3)
        self.assertEqual(np.isfinite(x).sum(),3)

    def test_checkout(self):
        p=np.tile([.7,.3],(3,len(self.i),1))
        enabled=np.zeros((len(self.link),3),bool);enabled[3,0]=True
        valid=np.ones((len(self.i),len(self.link)),bool)
        x=np.zeros((*valid.shape,2))
        x[2,0]=[-.1,.1]
        x[3,0]=[.1,-.1]
        ask=lambda:release(self.plan,self.link,dict(continue_if=enabled),x,valid,dict(p=p))
        np.testing.assert_equal(ask(),[-1,2,3,0])
        valid[2,0]=False
        np.testing.assert_equal(ask(),[-1,2,0,0])

    def test_fees(self):
        score=np.tile([1,4,2,2,6,1,3],(4,1))
        keys={WIDE:list(range(len(self.link)))}
        u,found=alternatives(self.archive,self.i,self.forms,dict(primary=score,backup=score),
                     dict(options=keys),self.plan)
        np.testing.assert_equal(u[DAY_AUTO],[-1,1,4,4])
        np.testing.assert_equal(u[FIX],[-1,2,6,6])
        np.testing.assert_equal(u[IDENT],[-1,2,4,4])
        self.assertTrue(found[1:].all())


if __name__=='__main__':unittest.main()
