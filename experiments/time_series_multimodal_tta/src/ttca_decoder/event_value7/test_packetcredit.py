import unittest
from value_packetcredit import np,mark,groups,attribution,score,EDGES,SEEDS


class TestPacketCredit(unittest.TestCase):
    def test_issued_ids_and_quantities(self):
        a=dict(a=np.array(['X','X','X','X']),b=np.array([1,1,1,1]),
               bill=np.ones(4,int),items=np.ones(4,int))
        b=a|dict(a=np.array(['X','Y','','X']),bill=np.array([1,1,0,1]),b=np.array([1,1,1,9]))
        self.assertEqual(mark(a,b).tolist(),[0,1,2,1])
        with self.assertRaises(AssertionError):mark(a,a|dict(bill=np.array([1,1,2,1])))

    def test_partition(self):
        a=np.array([[1,1,1],[2,2,2]]);b=np.zeros_like(a)
        q=groups(a,b,np.array([0,1,2]))
        self.assertEqual(q[0].tolist(),b.tolist())
        self.assertEqual(q[7].tolist(),a.tolist())
        self.assertEqual(q[5].tolist(),[[1,0,1],[2,0,2]])
        with self.assertRaises(AssertionError):groups(a,b,np.array([0,1,4]))

    def test_two_way_interaction(self):
        s=np.zeros((2,8));s[0,[3,7]]=1.;s[1,7]=-1.
        v=attribution(s)
        np.testing.assert_allclose(v,[[.5,.5,0.,1.],[-1/3,-1/3,-1/3,-1.]])

    def test_total_does_not_depend_on_edge_order(self):
        q={'aa':np.array([0,0,0,1]),'ma':np.array([1,0,1,1]),'am':np.array([1,0,0,1]),
           'mm':np.array([1,0,1,0]),'oa':np.array([1,1,1,1])}
        def g(a,b):
            return groups(np.tile(q[a],(len(SEEDS),1)),np.tile(q[b],(len(SEEDS),1)),np.array([0,2,1,1]))
        x=np.stack([g(a,b)for a,b in EDGES])
        d=dict(k=2,y=q['aa'],groups=np.stack([x,x]))
        result=score(d,np.array([[1.,1.,1.,1.],[3.,2.,1.,1.]]))
        np.testing.assert_allclose(result[:,:,-1,3],result[:,:,4,3])
        self.assertTrue(np.all(result[:,:,4,3]>0.))
