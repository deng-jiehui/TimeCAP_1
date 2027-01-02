"""Cross-location comparisons and refusal rules are identical for all issuers."""
import unittest
import numpy as np
import value_contrastbase as c
import value_duelledger as b
import value_strongbed as joint
import value_aftermean as after


def fixture():
    a=np.array([[3,5],[5,7],[3,5],[7,5],[8.,1.]])
    return dict(x=a[:,:,None],when=np.array([[7,7],[7,7],[21,21],[31,31],[0,41]]),
                times=np.arange(10,51,10),span=np.ones((*a.shape,1),int))


class Duels(unittest.TestCase):
    def test_same_report(self):
        x=fixture()
        q=dict(metric=0,left=0,right=1)
        d=np.arange(5)
        np.testing.assert_equal(c.compare(x,d,q)[0],[-2.,-2.,-2.,2.,np.nan])
        x['when'][0,1]=6;x['span'][1,1]=7
        np.testing.assert_equal(c.compare(x,d,q)[1],[False,False,True,True,False])
        x['when'][2]=31
        with self.assertRaises(AssertionError):c.compare(x,d,q)

    def test_edition(self):
        x=fixture()
        d=np.arange(5)
        np.testing.assert_equal(c.earlier(x,d,0),[-1,-1,1,2,-1])
        z=c.compare(x,d,dict(metric=0,left=0,right=-1))
        np.testing.assert_equal(z[0],[np.nan,np.nan,-2.,4.,np.nan])
        self.assertTrue(np.all(z[2][z[1]]>z[3][z[1]]))

    def test_members(self):
        r=[dict(unit=2,members=[1,2,3],metric=0,quantity='test')]
        self.assertEqual(c.units_for('any',r),[(2,-1)])
        self.assertEqual(c.units_for(c.BENCHMARK,r),[(2,1),(2,3)])
        d=c.layout('any',[r[0]|dict(unit=i)for i in range(4)])
        self.assertEqual(len(d),6)
        self.assertTrue(all(a['left']<a['right']for a in d))

    def test_no_self_pricing(self):
        h=dict(p=np.full((60,2),.5),step=np.repeat(b.WINDOWS,20),active=np.ones((60,2),bool),
            gain=np.full((60,2),.01),delta=np.zeros((60,2)))
        h['gain'][:20,0]*=2;h['gain'][20:40,1]*=4
        q=b.rival(h)
        np.testing.assert_equal(q,np.repeat([-1,0,1],20))
        h['gain'][40:,0]+=1000
        np.testing.assert_equal(q,b.rival(h))

    def test_no_reuse_of_missing_values(self):
        n=100
        a=dict(times=np.arange(n),end=np.arange(n)+1,p=np.full((3,n,2),.5),y=np.arange(n)%2)
        z=dict(times=np.array([201,202]),p=np.full((3,2,2),.5))
        x=a['y'][:,None].astype(float)
        v,_=b.infer(a,z,x,np.array([[np.nan],[1.]]))
        np.testing.assert_equal(v[0],0.)
        self.assertGreater(v[1,0,1],0)
        self.assertLessEqual(abs(v).max(),b.MAXIMUM)
        z['times'][0]=100
        with self.assertRaises(AssertionError):b.infer(a,z,x,np.ones((2,1)))

    def test_registry(self):
        self.assertEqual(len(joint.pairs(joint.direct())),15)
        self.assertEqual(joint.substitutions()[joint.AUTO],joint.joint.MECHANICAL)
        self.assertEqual(joint.substitutions()[joint.FULL],joint.joint.EQUAL)
        self.assertEqual(len(after.design()[0]),64)


if __name__=='__main__':unittest.main()
