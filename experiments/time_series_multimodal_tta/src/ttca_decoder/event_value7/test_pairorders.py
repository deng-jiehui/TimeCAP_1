import unittest

import numpy as np
import value_pairorders as orders
import value_pairreader as reader
import value_pairfactor as factor


class MatchedOrders(unittest.TestCase):
    def test_equal_schedule_differs_from_free_schedule(self):
        rows=[dict(section=i,arm=a)for i in (0,1)for a in (orders.ASK,orders.MAIN,orders.FACT,orders.POOL)]
        score=np.zeros((4,len(rows)))
        score[0,1]=.9;score[0,4]=.3
        score[1,0]=.1
        score[3,2]=1.
        raw=score.copy();raw[:,4]=1.
        q=orders.sell(rows,np.array([1,1,1,0],bool),score,raw)
        self.assertEqual(q[orders.PORTFOLIO].tolist(),[1,0,-1,-1])
        self.assertEqual(q[orders.STANDARD].tolist(),[4,0,-1,-1])
        self.assertEqual(q[orders.MATCH].tolist(),[0,0,-1,-1])
        self.assertEqual(q[orders.SPECIALIST].tolist(),[1,-1,-1,-1])
        self.assertEqual(q[orders.SAME].tolist(),[0,-1,-1,-1])
        self.assertEqual(q[orders.FORCED].tolist(),[1,0,4,-1])
        self.assertEqual(q[orders.BEGIN].tolist(),[4,0,-1,-1])
        self.assertEqual(q[orders.REVISED].tolist(),[1,0,-1,-1])

    def test_no_history_has_no_paid_action(self):
        schedule=orders.sell([],np.ones(6,bool),np.empty((6,0)),np.empty((6,0)))
        for array in schedule.values():np.testing.assert_array_equal(array,-1)
        self.assertTrue(all(name.split('strict_',1)[-1]in schedule for (p,g,r),names in factor.schedules()
                                   if p=='strict'for name in names))

    def test_shared_factor_no_new_queries_when_original_stops(self):
        rows=[dict(section=0,arm=k)for k in orders.TESTS if k!=orders.FACT]
        rank=np.ones((3,len(rows)))
        q=orders.sell(rows,np.ones(3,bool),rank,rank)
        a='robot_'+orders.SHARED+'_'
        b='robot_'+orders.ASSIGNED+'_'
        for k in orders.TESTS:np.testing.assert_array_equal(q[a+k],-1)
        np.testing.assert_array_equal(q[b+orders.FACT],-1)
        self.assertTrue((q[b+orders.MAIN]>=0).all())

    def test_single_and_pooled_reading(self):
        b=dict(pos=np.array([0,0,2]),weight=np.array([.5,.5,1.]),
             d=dict(a=np.array([[.1,-.1],[.3,-.3],[.4,-.4]])))
        q=np.array([0,-1,2])
        np.testing.assert_allclose(reader.response(b,'a',q,True),[[.2,-.2],[0,0],[.4,-.4]])
        np.testing.assert_allclose(reader.response(b,'a',q,False),[[.1,-.1],[0,0],[.4,-.4]])

    def test_cached_material_does_not_charge_unscheduled_search(self):
        hit=np.array([True,True,False,True]);q=np.array([2,-1,2,2])
        z=dict(p=np.full((3,len(q),2),.5))
        x=hit[:,None]*np.array([[.1,-.1]])
        a={2:dict(hit=hit,total=hit.astype(int),doc=np.array([1,2,-1,3]),multi=hit,section=0,
           variants={'':(x,[.3,.1]),reader.TIME:(x*.3,[.5,.25])})}
        m,d,g=reader.observed(z,q,a)
        self.assertEqual(m['hit'].tolist(),[True,False,False,True])
        self.assertEqual(m['doc'].tolist(),[1,-1,-1,3])
        np.testing.assert_array_equal(d[1:3],0.)
        np.testing.assert_array_equal(g[1],0.)
        k,y,b=reader.observed(z,q,a,reader.TIME)
        np.testing.assert_array_equal(k['doc'],m['doc'])
        np.testing.assert_allclose(d*.3,y)

    def test_equal_evidence_cannot_change_result(self):
        x=dict(p=np.ones((3,2,2))*.5,pred=np.ones((3,2),int))
        a=dict(section=np.zeros(2),doc=np.array([1,2]),hit=np.ones(2,bool),multi=np.ones(2,bool))
        y=dict(p=x['p'].copy(),pred=x['pred'].copy())
        y['p'][:,0,0]+=.1
        with self.assertRaises(AssertionError):reader.equality(x,y,a,a)
        self.assertEqual(reader.equality(x,y,a,a|dict(doc=np.array([3,2])))['probability'],1)


if __name__=='__main__':unittest.main()
