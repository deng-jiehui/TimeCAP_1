"""Only corroborated evidence may be priced, and a refusal is an exact no-op."""
import unittest
from value_reroute import np,possible,execute
from value_relay import price,proposals,priority,newest


def past(a=1.,b=1.):
    local=dict(score=a,proper=1.,n=100)
    foreign=dict(score=b,proper=2.,n=100)
    create=lambda x:dict(true=x,random=dict(x,proper=-1.))
    return dict(key=['family','agency'],title='Article',
                views=dict(domestic=create(local),peers=create(foreign),common=create(foreign)))


class Transfer(unittest.TestCase):
    def test_veto(self):
        self.assertEqual(price(past(-1.),'replicated'),0.)
        self.assertEqual(price(past(1.,-1.),'replicated'),0.)
        self.assertGreater(price(past(1.,-1.),'local'),0.)
        self.assertEqual(price(past(),'shuffled'),0.)
        self.assertAlmostEqual(price(past(),'replicated'),.01)
        d=proposals([dict(rows=[past()]),dict(rows=[past(-1.)])])
        self.assertEqual(d[0]['values']['replicated'],0.)

    def test_graded(self):
        d=proposals([dict(rows=[past()])])[0]
        scores=dict(mean=[.2,.1,.7],related=False)
        self.assertEqual(priority(d,scores),0.)
        self.assertAlmostEqual(priority(d,scores,filter_='weighted'),.002)

    def test_time_first(self):
        rows=dict(i=[0,0,1],key=['a','b','c'],body=['one','two','three'],time=[4,3,1])
        np.testing.assert_array_equal(newest(rows,[1,2,0],3),[0,2,-1])

    def test_visible_only(self):
        p=np.tile([[.5,.5],[.99,.01]],(3,1,1))
        z=dict(p=p,off=np.zeros_like(p),slope=np.ones_like(p),pred=p.argmax(-1))
        np.testing.assert_array_equal(possible(z,np.array([[0.,.3],[.4,.1]])),[True,False])

    def test_reject_mismatch(self):
        p=np.tile([.7,.3],(3,3,1))
        z=dict(p=p,off=0*p,slope=0*p+1.,pred=p.argmax(-1),times=np.arange(3))
        ctx=dict(z=z,rows=dict(domestic=np.tile([0.,1.2],(3,1))),
                 b=dict(access=np.arange(3)[:,None],status=np.array([['search']]*3)),
                 actual=np.array([[0],[1],[0]]),scores={'test':np.ones((3,2))},names={'exact@0':0,'subject@0':0})
        r=execute(ctx,'test',(np.zeros(3,int),np.array([1,1,0],bool)),how='subject')
        np.testing.assert_array_equal(r['request'][0],[0,0,-1])
        np.testing.assert_array_equal(r['observed'][0],[1,1,0])
        np.testing.assert_array_equal(r['pred'][0],[1,0,0])
        np.testing.assert_array_equal(r['p'][:,1:],p[:,1:])


if __name__=='__main__':unittest.main()
