import unittest
from value_boundarycost import filter_pairs,np,questions
from value_family import pairs


class Receipt(unittest.TestCase):
    def test_policy(self):
        self.assertEqual(len(pairs(questions())),20)
        a=np.broadcast_to(np.eye(3)[[0,1,0]],(3,3,3)).copy()
        b=a.copy()
        b[:,0]=[0.,1.,0.];b[0,1]=[0.,0.,1.]
        z=dict(off=np.zeros_like(a),slope=np.ones_like(a),p=a,pred=a.argmax(-1))
        q=np.array([0,0,-1]);x=np.broadcast_to(q,(3,3))
        src=dict(request=x,observed=x>=0,asked=x>=0,step=abs(b-a).max(-1),p=b,pred=b.argmax(-1))
        u,d=filter_pairs(z,src,q,[dict(a=0,b=1)])
        np.testing.assert_equal(d,[False,True,False])
        np.testing.assert_equal(u['p'][:,1:],a[:,1:])
        np.testing.assert_equal(u['p'][:,0],b[:,0])
        np.testing.assert_equal(u['request'],x)
        self.assertEqual(src['pred'][0,1],2)


if __name__=='__main__':unittest.main()
