"""Contrast tests share the search service, date and number of allotted actions."""
import unittest
import numpy as np
import value_crosscue as c
import value_cuefacts as r
import value_cueprice as h
import value_cuejudge as j
import value_cuedeal as v


class CueTests(unittest.TestCase):
    def test_literal_direction(self):
        self.assertEqual(c.parse('dry / showers rain')['groups'],[['dry'],['showers','rain']])
        self.assertEqual(c.parse('rain rain / clouds')['status'],'invalid')
        self.assertEqual(c.parse('shower / showers')['status'],'invalid')
        self.assertEqual(c.parse('storm / clouds 2015')['status'],'invalid')
        self.assertEqual(c.parse('severe / hail / wind')['status'],'invalid')
        self.assertEqual(c.parse('STOP')['status'],'stop')

    def test_size_and_empty(self):
        row={c.ARM:[['wet','storm','rain'],['wind','dry','calm']]}
        self.assertEqual(c.control(row,c.AUTO,[1,2])['groups'],[['wet'],['wind','dry']])
        self.assertFalse(c.control(row,c.AUTO,[0,0])['groups'])

    def test_conditional_terms(self):
        rating=c.score(np.eye(4),np.ones((4,1)),np.array([-1.,1.,0.,0.]))
        self.assertGreater(rating[1],0)
        self.assertAlmostEqual(rating[0],-rating[1])
        z=c.eligible(['drift','rally','rallies','sell','rates'],['rates','rally'],np.ones(5,bool))
        self.assertEqual(z.tolist(),[0,3])

    def test_duplicate_and_blank(self):
        a=np.array([1.,0.,0.,2.])
        b=np.array([1.,0.,2.,0.])
        u=r.readout(a,b)
        np.testing.assert_array_equal(u[:2],np.zeros(2))
        np.testing.assert_allclose(u,-r.readout(b,a))
        self.assertTrue((abs(u)<1.).all())

    def test_no_automatic_reversal(self):
        p=np.full((20,2),.5)
        d=np.array([[1.,-1.]])
        y=np.arange(20)%2
        x=np.where(y[:,None]==0,1.,-1.)
        self.assertGreater(h.estimate(x,d,p,y)[0],0.)
        np.testing.assert_array_equal(h.estimate(-x,d,p,y),[0.])
        np.testing.assert_array_equal(h.estimate(x*0,d,p,y),[0.])

    def test_bounded_projection(self):
        x=np.array([[0.,0.],[20.,-20.]])
        v=h.project(x)
        self.assertLessEqual(abs(v).max(),h.MAXIMUM+1.e-10)
        np.testing.assert_array_equal(v[0],[0.,0.])

    def test_no_order(self):
        n=4;k=len(r.RULES)
        g={'columns':np.ones(k,int),'price':np.ones(k)}
        move,m=j.inspect(np.ones((n,k)),np.ones((k,2)),g,np.ones((n,k),bool),r.ARM,
                         [-1,1,2,8],[1])
        np.testing.assert_array_equal(m['earned'],[False,True,False,False])
        np.testing.assert_array_equal(move[:,0],[0.,1.,0.,0.])

    def test_allocator_cannot_change_service(self):
        k=len(r.RULES);m=j.ENOUGH
        g=dict(columns=np.repeat([0,1],k),hits=np.ones((m,2*k),bool),gain=np.ones((m,2*k)),
               net=np.zeros((m,2*k)),price=np.ones(2*k))
        x=np.tile([1.,20.],(m,1))
        h=dict(brier=x,net=x,active=x>0.)
        words=[dict(channel='a'),dict(channel='b')]
        src=np.array([0,1,-1])
        switched=v.plan(g,h,np.ones((3,m)),src,{},words,tests=[(v.ANY,r.ARM)])
        np.testing.assert_array_equal(switched[v.ANY+'_'+r.ARM],src)


if __name__=='__main__':unittest.main()
