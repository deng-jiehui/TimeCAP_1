"""Small synthetic unit tests, no experiment or GPU needed."""
import unittest
import numpy as np
from effects import branches, update
from preference import pairs,rewards
from observations import followup
from trajectories import unique

class TestLogic(unittest.TestCase):
    def test_budget(self):
        docs=[dict(uid="A",textsha="a",ts=100),dict(uid="A",textsha="b",ts=80),
              dict(uid="B",textsha="a",ts=90),dict(uid="C",textsha="c",ts=70)]
        self.assertEqual(unique([0,1,2,3],docs),[0,3])
    def test_no_evidence(self):
        p=np.array([[.25,.75],[.5,.5]])
        self.assertTrue(np.array_equal(p,update(p,np.zeros_like(p))))
        x=np.zeros((2,5,2))
        x[0,0]=[.5,-.5]
        ids=np.full((2,5),-1)
        ids[0,0]=4
        u=branches(x,ids)
        for j in range(3):
            np.testing.assert_array_equal(u[:,j],x[:,0])
    def test_preference(self):
        y=np.array([0,1,0])
        v=np.array([[[1,0],[.5,.5],[0,1]]]*3)
        r,i,j,w=pairs(rewards(y,v),np.array([True,True,False]))
        self.assertEqual(len(r),6)
        np.testing.assert_allclose(w.sum(),2)
        np.testing.assert_array_equal(i<j,r==0)
        self.assertEqual(len(pairs(np.zeros_like(v[:,:,0]),np.ones(3,bool))[0]),0)
    def test_mask(self):
        def msg(body):
            return followup("same p","same pool",["q1","q2","q3"],"publisher and age",body)
        self.assertEqual(msg("full article").replace("full article","[body withheld]"),msg("[body withheld]"))
        self.assertIn("publisher and age",msg("[body withheld]"))

if __name__=="__main__":
    unittest.main()
