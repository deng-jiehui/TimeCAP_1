"""Admitted field, explicit refusal, abstention and handle binding."""
import unittest
from value_offerdesk import np,best,match,execute,MAXIMUM
from value_regionindex import resolve,words,signature,vectorize


class Order(unittest.TestCase):
    def test_stop(self):
        a=np.array([[0.,.17,.09],[0.,0.,0.]])
        m=np.array([[0,-1],[2,1]])
        x,g=best(a,m)
        np.testing.assert_array_equal(x,[1,-1])
        np.testing.assert_array_equal(g,[1,-1])
        np.testing.assert_array_equal(match(g,np.array([2,0])),[0,-1])
        u,v=best(a,np.full_like(m,-1))
        np.testing.assert_array_equal(u,[-1,-1])
        np.testing.assert_array_equal(v,[-1,-1])

    def test_hiding(self):
        p=np.full((3,3,2),.5)
        z=dict(pred=np.zeros((3,3),int),p=p,off=0.,slope=1.)
        a=np.ones((18,4))
        h=dict(k=2,w=np.ones((3,18)),local=(a,a,a))
        d=dict(seen=np.ones((3,2),bool),ok=np.ones((3,2),bool),
               shift=np.full((3,2,2),MAXIMUM))
        d['seen'][1,0]=False
        order=np.array([1,1,-1])
        raw=execute('dummy',z,order,h,d)
        hidden=execute('dummy',z,order,h,d,hide=True)
        np.testing.assert_array_equal(hidden['p'],p)
        np.testing.assert_array_equal(raw['p'][:,1:],p[:,1:])
        self.assertTrue((raw['p'][:,0,1]>.5).all())
        h['local']=(-a,a,a)
        np.testing.assert_array_equal(execute('dummy',z,order,h,d)['p'],p)

    def test_code(self):
        book=[dict(issuer='SX5E'),dict(issuer='SX7E')]
        titles=[words('SX5E regional level'),words('SX7E level')]
        text='SX7E regional level'
        a=resolve(text,'search',book,titles,titles,np.array([[1.,0.],[.6,.8]]),
            {signature(vectorize(text)):np.array([1.,0.])})
        self.assertEqual(a['index'],1)
        self.assertNotIn(0,a['matched'])
