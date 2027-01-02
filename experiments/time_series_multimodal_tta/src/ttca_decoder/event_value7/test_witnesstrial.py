"""Mechanism checks run before any calibration lookup."""
import unittest
import numpy as np
import value_witnessorders as o
import value_witnesstrial as w


class Pricing(unittest.TestCase):
    def test_budget(self):
        frame=dict(program=[([2,3,4],1,2),([1,2,3],1,2),([2,3,4],2,2)],
                   options={k:[0]for k in o.POOL},paired={k:{'0':1}for k in o.COMPARE},
                   same_event={'0':[1]},same_sources={'0':[2]})
        frame['options'][o.RANK]=[1]
        score=np.array([[.3,.5,.1],[0.,.1,.4],[.6,0.,0.],[.4,.3,.1]])
        allow=np.array([True,True,True,False])
        cert=np.array([True,False,True])
        d=o.assign(frame,allow,score,cert,score,score)
        np.testing.assert_equal(d[o.BOTH],[0,-1,0,-1])
        np.testing.assert_equal(d[o.RANK],[-1]*4)
        np.testing.assert_equal(d[o.MATCHED],[1,-1,1,-1])
        np.testing.assert_equal(d[o.BY_SOURCE],[2,-1,2,-1])
        np.testing.assert_equal(d[o.OPEN],[0]*4)
        np.testing.assert_equal(d[o.ALLOWED],[0,0,0,-1])
        self.assertEqual(set(d),set(o.VERSIONS))

    def test_equal_cost(self):
        a=np.array([0,0,0,0,-1,0]);b=np.array([1,1,1,1,-1,1])
        g={v:np.ones((6,2),int)for v in ('records','known','bill')}
        g['seen']=np.ones((6,2),bool)
        g['seen'][3,1]=False
        g['records'][0,1]=2;g['bill'][1,1]=2;g['known'][2,1]=2
        np.testing.assert_equal(w.balanced(a,b,g),[0,0,0,0,0,1])

    def test_factor(self):
        self.assertEqual(len(o.FACTOR),6)
        self.assertEqual(o.FACTOR[o.NO_WORD],(o.PAID,o.HIDDEN))
        self.assertEqual(o.FACTOR[o.NO_TOPIC],(o.HIDDEN,o.PAID))
        self.assertEqual(len(set(o.LABELS)),len(o.LABELS))


if __name__=='__main__':unittest.main()
