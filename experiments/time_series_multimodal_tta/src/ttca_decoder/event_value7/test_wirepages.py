import unittest
import numpy as np
from value_wirepages import admitted,search,HORIZON,replaces


class Timely(unittest.TestCase):
    def setUp(self):
        self.t=2*HORIZON
        a=self.t
        self.docs=[dict(cut=a+n,ready=a+r,key=k)for n,r,k in
              [(-500,-HORIZON,1),(-300,-301,2),(-120,-200,3),(0,-99,2),(10,-4,4)]]
        self.seen=np.array([d['cut']for d in self.docs])

    def test_only_previously_seen(self):
        # Last page revision existed earlier but was first downloaded for a later decision.
        np.testing.assert_equal(admitted(self.docs,self.seen,self.t),[3,2])
        np.testing.assert_equal(admitted(self.docs,self.seen,self.t-1),[2,1,0])
        self.docs[1]['ready']=self.docs[1]['cut']
        with self.assertRaises(AssertionError):admitted(self.docs,self.seen,self.t)

    def test_citation_unit(self):
        keys=np.array([['x','y',''],['','y','x']])
        v={'x':np.array([1.,0.]),'y':np.array([0.,1.])}
        docs=np.array([[1.,1.],[1.,.9],[0.,1.],[1.,0.],[9.,9.]])
        d=search(keys,np.array([self.t,self.t-1]),v,self.docs,self.seen,docs)
        np.testing.assert_equal(d['page'],[[3,2,-1],[-1,2,1]])
        np.testing.assert_equal(d['page_count'],[[2,2,0],[0,3,3]])

    def test_tie_and_no_answer(self):
        old=np.array([-1,4,3,8,-1]);new=np.array([1,2,-1,2,-1])
        p=replaces(old,np.array([0.,.2,-.4,.2,0.]),new,np.array([-.2,.2,0.,.21,0.]))
        np.testing.assert_equal(p,[True,False,False,True,False])


if __name__=='__main__':unittest.main()
