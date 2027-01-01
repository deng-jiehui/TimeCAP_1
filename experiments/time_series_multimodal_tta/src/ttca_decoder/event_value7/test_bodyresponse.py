"""One reader with no query identity. Only historical automatic returns teach this mapping."""
import unittest
import numpy as np
from value_bodyresponse import (fit,evaluate_keys,MAXIMUM,ENOUGH,RAW,MECHANICAL)
from value_meaningterms import identical,READY,MISTAKE


class SharedReader(unittest.TestCase):
    def setUp(self):
        self.n=2*ENOUGH
        self.p=np.column_stack((np.linspace(.3,.7,self.n),np.linspace(.7,.3,self.n)))
        self.z=dict(p=self.p[None])
        self.labels=np.arange(self.n)%2
        self.rows=[dict(author=k)for k in (RAW,MECHANICAL,MISTAKE)]
        self.u=np.tile(self.labels[:,None],(1,3))
        self.x=np.eye(3)
        self.past=np.arange(self.n)

    def model(self,x):
        return fit(self.z,self.past,self.labels,self.rows,x,self.x)

    def test_observation_or_miss(self):
        q=self.model(self.u)
        slots=self.u.copy();slots[:,2]=-1
        x=evaluate_keys(q,self.p,slots,self.x)
        self.assertGreater(abs(x).max(),0.)
        self.assertLessEqual(abs(x).max(),MAXIMUM)
        np.testing.assert_array_equal(x[:,0],x[:,1])
        self.assertFalse(x[:,2].any())
        self.assertTrue((x[np.arange(self.n),0,self.labels]>0).all())

    def test_repeated_text_and_proposal_cannot_change_fit(self):
        r=self.u.copy();r[:,1]=-1;r[:,2]=1-r[:,0]
        a,b=self.model(self.u),self.model(r)
        for name in a:np.testing.assert_array_equal(a[name],b[name])

    def test_below_history_requirement(self):
        u=self.u.copy();u[:-1,:]=-1
        self.assertFalse(self.model(u)['beta'].any())

    def test_constant_text(self):
        u=self.u*0
        q=self.model(u)
        np.testing.assert_allclose(q['beta'],0.,atol=1.e-12)

    def test_vector_identity(self):
        plan=[dict(tag='q',author=k,status=READY)for k in (RAW,MISTAKE)]
        vectors={('q',k):np.array([0.,1.])for k in (RAW,MISTAKE)}
        a,b=identical(plan,vectors)
        self.assertEqual(a,b)


if __name__=='__main__':unittest.main()
