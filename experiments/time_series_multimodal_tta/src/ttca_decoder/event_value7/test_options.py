"""Pre-query decision value can be positive only if the answer could change a winner."""
import unittest
import numpy as np
from value_bidbook import prior_value,order,execute,coupling,merit,WRITERS,CELLS,REFERENCE


class Decisions(unittest.TestCase):
    @staticmethod
    def example():
        p=np.tile([[.6,.4],[.99,.01],[.6,.4]],(3,1,1))
        z=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p))
        m=len(WRITERS)
        d=dict(c=np.array([1]),mu=np.full((m,3,1),.5),fit=np.ones((m,len(CELLS),1)),
               seen=np.tile([[1.],[0.],[np.nan]],(m,1,1)))
        return z,d

    def test_opportunity(self):
        z,d=self.example()
        mu=d['mu'][0];hit,miss=coupling(z['p'][:,:,[1]],mu,np.array([1.]))
        v=prior_value(z,d['c'],mu,hit,miss)
        self.assertGreater(v[0,0],.0)
        np.testing.assert_array_equal(order(v)[0],[0,-1,0])
        self.assertEqual(v[0,0],v[2,0])
        self.assertTrue(np.all(prior_value(z,d['c'],mu,hit*0.,miss*0.)<1.e-10))

    def test_missing_and_absent(self):
        z,d=self.example();j=np.zeros(3,int)
        r=dict(event=np.array([1.]),absent=np.array([-1.]))
        out=execute(z,d,REFERENCE,j,j>=0,r,post='by_reply')
        np.testing.assert_array_equal(out['observed'][0],[True,True,False])
        np.testing.assert_array_equal(out['pred'][0],[1,0,0])
        np.testing.assert_array_equal(out['p'][:,1:],z['p'][:,1:])
        blind=execute(z,d,REFERENCE,j,j>=0,r,design='empty')
        np.testing.assert_array_equal(blind['p'],z['p'])
        q=execute(z,d,REFERENCE,j,j>=0,r,post='none')
        self.assertLess(q['p'][0,1,1],z['p'][0,1,1])
        np.testing.assert_array_equal(q['p'][:,2],z['p'][:,2])

    def test_no_cost_improvement(self):
        row=dict(gain=np.array([0.,1.,1.,1.]),diff=np.array([1.,0.,1.,1.]),loss2=np.zeros(4),
                 earlier=np.zeros(4),f=np.array([1.,1.,0.,1.]))
        np.testing.assert_array_equal(merit(row,'timely'),[0.,0.,0.,1.])


if __name__=='__main__':unittest.main()
