"""Nested evidence must preserve the chance outside the observed interval."""
import unittest
import numpy as np
import value_subevent as s
import value_tutor as tutor
import value_tutorpay as pay


class SubEvidence(unittest.TestCase):
    def test_identity(self):
        a=np.array([[.1,.2,-.3],[.2,-.2,0.]])
        np.testing.assert_allclose(s.transfer(np.eye(3),a),a)
        independent=np.ones((2,3))/3.
        np.testing.assert_allclose(s.transfer(independent,a),0.)

    def test_mass(self):
        channel=np.array([[1.,0.],[.4,.6]])
        delta=s.transfer(channel,np.array([[0.,-100.],[0.,1.]]))
        ratio=np.exp(delta[:,1]-delta[:,0])
        self.assertAlmostEqual(ratio[0],.4)
        self.assertGreater(ratio[1],1.)
        self.assertLess(ratio[1],np.e)

    def test_split(self):
        x=np.array([[0,0,0],[0,1,0],[1,0,0],[0,0,0]])
        y=np.array([0,1,1,0]);ii=np.arange(4)
        q,k=s.subtarget(x,{},y,ii,(0,1),'subset',None,2)
        t=s.channel(y,q,2,k)
        np.testing.assert_allclose(t,[[1.,0.],[.5,.5]])
        np.testing.assert_array_equal(s.transfer(t,np.zeros((2,2))),0.)

    def test_syntax(self):
        self.assertEqual(tutor.parse('STOP'),('stop','',''))
        self.assertEqual(tutor.parse('Press stories last 60 minutes | newer counts'),
                         ('search','Press stories last 60 minutes','newer counts'))
        self.assertEqual(tutor.parse('Price drop | NONE'),('search','Price drop',''))
        self.assertEqual(tutor.parse('A | B | C')[0],'invalid')

    def test_pair(self):
        z=dict(off=np.zeros((3,4,2)),slope=np.ones((3,4,2)),p=np.tile([.7,.3],(3,4,1)))
        first=np.tile([-.3,.3],(4,1))
        second=np.tile([-.1,.1],(4,1));second[1]*=-1
        result=pay.combine(z,first,second,np.array([True,True,True,False]),
                   np.array([True,True,False,False]),'corroborate')
        np.testing.assert_allclose(result[0],[-.2,.2])
        np.testing.assert_array_equal(result[1:3],0.)
        np.testing.assert_array_equal(result[-1],first[-1])


if __name__=='__main__':unittest.main()
