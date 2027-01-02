import unittest
from value_sensetrial import (np,SEED,program,evidence,source,offers,searcher,opportunities,
               DIRECTIONS,MAXIMUM,SUPPORT_MIN,NO_WEIGHT,BOTH)
from value_family import pairs
from value_sensetrial import primary,further


class EventBearing(unittest.TestCase):
    def test_order_and_repeated_versions(self):
        d=dict(field=['a','b','unused'],time=np.array([12,24,36]),bill=np.ones((3,3),int),
           when=np.array([[1,2,3],[1,16,10],[29,27,34]]),
           row=np.array([[1,1,1],[1,2,2],[3,3,3]]),other=np.zeros((3,3),int),
           x=np.array([[2,3,4],[2,5,6],[7,8,9]],float))
        m=[dict(idx=[0,1]),dict(idx=[2])]
        i=np.arange(3)
        allow=np.array([[1,0],[1,0],[0,1]],bool)
        r=source.selected(d,i,allow,m)
        np.testing.assert_equal(r['count'],[[2,0],[1,0],[0,1]])
        np.testing.assert_equal(r['latest'],[[2,0],[16,0],[0,34]])
        x=source.values(d,i,r)
        np.testing.assert_equal(x,[[2,3,np.nan],[np.nan,5,np.nan],[np.nan,np.nan,9]])

    def test_invariance_to_other_queries(self):
        n=3*SUPPORT_MIN
        a=np.linspace(-4.,4.,n)
        p=np.full((n,2),.5);y=(a>0).astype(int)
        x=np.column_stack([a,np.arange(n)%2])
        q=p[:3];u=np.array([[-3.,1.],[3.,0.],[np.nan,1.]])
        fields=[dict(idx=[0]),dict(idx=[1])]
        rules=source.actions(2,2)
        f=lambda v:evidence(p,y,x,q,v,fields,rules)['shift']
        first=f(u)
        u[:,1]=np.nan
        changed=f(u)
        np.testing.assert_equal(first[:,:2],changed[:,:2])
        self.assertGreater(first[1,0,1],0.)
        self.assertFalse(first[0,0].any())
        self.assertFalse(first[2,0].any())
        self.assertLessEqual(np.abs(first).max(),MAXIMUM)
        self.assertFalse(first[:,1].any())

    def test_opportunity(self):
        p=np.array([[[.6,.4],[.95,.05],[.3,.7]]])
        z=dict(p=p,pred=p.argmax(2),off=np.zeros_like(p),slope=np.ones_like(p))
        ok=opportunities(z,source.actions(1,2))
        np.testing.assert_equal(ok,[[1,1,0,0],[0,0,0,0],[0,0,1,1]])

    def test_directions_and_stop(self):
        self.assertEqual(searcher.parse('HIGHER: recent local rainfall')[2],'higher')
        self.assertEqual(searcher.parse('lower business conditions')[2],'lower')
        self.assertEqual(searcher.parse('STOP')[0],'stop')
        self.assertEqual(searcher.parse('not available')[0],'invalid')
        self.assertEqual(searcher.parse('low traffic volume')[0],'invalid')

    def test_pooled_rank(self):
        rows=[dict(slot=1,codes=[0,1,2],method=BOTH),dict(slot=2,codes=[2,1,0],method=BOTH)]
        q=offers.pool(4,rows)
        self.assertEqual(q['value'],[1.,.5,1.,0.])
        self.assertEqual(q['first'],[1,1,2,-1])
        self.assertEqual(offers.pool(4,[r|dict(method=NO_WEIGHT)for r in rows])['value'],[1.,1.,1.,0.])

    def test_unique(self):
        self.assertTrue(pairs(primary()))
        self.assertTrue(pairs(further()))


if __name__=='__main__':unittest.main()
