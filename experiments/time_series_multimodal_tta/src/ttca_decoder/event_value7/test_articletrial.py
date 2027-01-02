import unittest
import numpy as np
import value_articletrial as u


class TestReader(unittest.TestCase):
    def test_counterfactual(self):
        d={u.JOINT:np.array([[[5],[2],[1]]]),u.IDF:np.array([[[1],[0],[3]]]),
           u.SCORE:np.array([[[0.2],[-0.4],[1.]]]),
           'doc':np.array([[10]]),'available':np.array([[9]]),'buy':np.ones((1,3),bool),'heads':[0,1,-1]}
        a=u.transform(d,u.SOFT,idx=[2,0])
        np.testing.assert_equal(a['raw'][:,:,0],[[3,5]])
        use=np.array([[True,False,True]])
        b=u.transform(d,u.SCORE,active=use)
        np.testing.assert_equal(b['raw'][:,:,0],[[5,0,1]])
        self.assertTrue(np.isnan(b['reading'][0,1,0]))
        self.assertEqual(b['reading'][0,0,0],.2)
        self.assertEqual(d[u.JOINT][0,1,0],2)

    def test_protected(self):
        d={u.ANY:np.array([[[1],[0]]]),'doc':np.array([[2]]),
              'available':np.array([[1]]),'buy':np.array([[True,False]])}
        with self.assertRaises(AssertionError):u.transform(d,u.ANY,active=np.ones((1,2),bool))

    def test_matched(self):
        x=0
        v={}
        for m in u.SCHEMES:
            for k in u.ALIGNED:
                v[m+'_'+k]=x;x+=1
        groups=u.work(v)
        for m in u.SCHEMES:
            if m!=u.JOINT:
                for k in u.ALIGNED:self.assertEqual(groups[m][m+'_'+u.SWITCH+k],v[u.JOINT+'_'+k])
        self.assertTrue(len(u.pairs(u.primary()))>30)
        self.assertTrue(len(u.pairs(u.secondary()))>30)


if __name__=='__main__':unittest.main()
