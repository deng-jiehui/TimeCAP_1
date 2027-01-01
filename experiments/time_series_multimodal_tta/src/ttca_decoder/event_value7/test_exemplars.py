"""No GPU or actual outcomes required."""
import unittest
import numpy as np
from value_exemplars import (pooled,contrast,matched,decode,comparison,ENOUGH,excerpts,normalize)
from value_meaningbank import pick,MAX_AGE,matching,lookup


class TestExemplars(unittest.TestCase):
    def test_equal_issue_mass(self):
        d=dict(owner=np.array([1,1,2]),groups=np.array(['foo']*3),keys=np.array([0,0,1]),X=np.eye(2))
        x=pooled(np.array([0,1,2]),d)
        np.testing.assert_allclose(x['foo'][0],np.ones(2)/np.sqrt(2))
        self.assertEqual(pooled(np.array([],int),d),{})

    def test_tie_resolution(self):
        x=np.array([[.1,.83,.75],[.1,.72,.75],[.1,.72,.76]])
        when=np.array([2,3,3]);ids=np.array([8,5,7])
        np.testing.assert_array_equal(pick(x,when,ids,4),[1,0,2])
        with self.assertRaises(AssertionError):pick(x,when,ids,3)
        with self.assertRaises(AssertionError):pick(x,when,ids,4+MAX_AGE)

    def test_alignment(self):
        x=np.array([[1.,0.],[0.,1.],[.4,.8]])
        np.testing.assert_allclose(matching(x,x[:1]),x[:,:1])
        np.testing.assert_array_equal(lookup(dict(j=np.array([1,6,9])),[6,1]),[1,0])
        with self.assertRaises(AssertionError):lookup(dict(j=np.array([1,6,9])),[3])

    def test_shift(self):
        p=np.array([[.1,.9],[.9,.1],[.8,.2],[.2,.8]])
        w=matched(p,np.array([0,1]),np.array([2,3]))
        self.assertAlmostEqual(w.sum(),1.)
        self.assertGreater(w[0,1],w[0,0])
        self.assertIsNone(matched(p,[],[1,2]))

    def test_agreement_in_disjoint_history(self):
        n=max(20,ENOUGH)*2
        p=np.full((n,2),.5);side=np.arange(n)%2==1
        x=np.eye(2)[side.astype(int)]
        k=contrast(x,p,side)
        np.testing.assert_allclose(k['vector'],np.array([-1,1])/np.sqrt(2))
        self.assertIsNone(contrast(x,p,np.ones(n,bool)))
        x[n//2:]=x[n//2:,::-1]
        self.assertIsNone(contrast(x,p,side))

    def test_dates_and_abstention(self):
        self.assertEqual(decode('STOP'),('stop',''))
        self.assertEqual(decode('station report wet in 2022')[0],'dated')
        self.assertEqual(decode('exact growth near 6.26%')[0],'dated')
        self.assertEqual(decode('local rain after cold front')[0],'search')
        self.assertEqual(decode('read https://example.org/help')[0],'invalid')


if __name__=='__main__':unittest.main()
