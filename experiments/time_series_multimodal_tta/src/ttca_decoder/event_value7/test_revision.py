"""Rewriting must leave the chosen clock and its learned acceptance policy unchanged."""
from value_apprentice import np,swap,read_as
from value_anchor import step
from value_journal import leaders
import unittest


class Edit(unittest.TestCase):
    def test_same_issue_or_free(self):
        ctx=dict(defs=[dict(arm='informed@2',topic=['a','b',0],goal=2),
            dict(arm='disproof',topic=None),dict(arm='teach@2',topic=['a','b',0],goal=2),
            dict(arm='earlier',topic=None)])
        x=np.array([0,0,3,-1])
        np.testing.assert_array_equal(swap(ctx,x,'teach'),[2,2,3,-1])
        np.testing.assert_array_equal(swap(ctx,x,'disproof'),[1,1,1,-1])
        np.testing.assert_array_equal(x,[0,0,3,-1])

    def test_rejection_and_refusal_are_distinct(self):
        p=np.tile([.6,.4],(3,4,1))
        z=dict(p=p,pred=p.argmax(-1),off=0*p,slope=np.ones_like(p))
        status=np.array([['search',v]for v in ['stop','empty','search','search']])
        a=dict(doc=np.array([['old',k]for k in ['','','new','new']]),status=status)
        ok=np.column_stack([np.ones(4,bool),[False,False,True,True]])
        ctx=dict(z=z,a=a,ok=ok,signal=np.tile([[[0.,0.],[-1.,1.]]],(4,1,1)),
                 price=np.tile([0.,0.,1.],(4,2,1)))
        col=np.zeros(4,int)
        r=read_as(ctx,col+1,col,np.array([1,1,0,1],bool),'at_issue')
        np.testing.assert_array_equal(r['request'][0],[-1,1,-1,1])
        np.testing.assert_array_equal(r['asked'][0],[False,True,False,True])
        np.testing.assert_array_equal(r['observed'][0],[False,False,False,True])
        np.testing.assert_array_equal(r['p'][:,:3],p[:,:3])
        self.assertTrue((r['pred'][:,3]==1).all())
        self.assertEqual(ctx['a']['doc'][3,0],'old')

    def test_order_and_wrong_way(self):
        p=np.tile([.6,.4],(3,30,1))
        z=dict(p=p,off=0*p,slope=np.ones_like(p))
        z['off'][:,:,1]=.5
        np.testing.assert_array_equal(leaders(z)[0],[1,0])
        self.assertEqual(step(z,np.tile([1.,-1.],(30,1)),np.ones(30,int)),0.)
        self.assertAlmostEqual(step(z,np.tile([1.,-1.],(30,1)),np.zeros(30,int)),32./36.8)


if __name__=='__main__':unittest.main()
