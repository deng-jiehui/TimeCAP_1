import unittest
from value_passagecredit import (np,layout,weight,fit,scale,MAXIMUM,design,evidence,
     normalize,FIRST,document_rank,DIM)


class TestPublications(unittest.TestCase):
    def test_identity(self):
        v=dict(owner=np.array([2,1,4,1,1,4]),j=np.arange(6),
             keys=np.array([0,1,2,2,1,2]),time=np.array([2,1,3,1,1,3]),
             X=np.eye(3))
        r=layout(v)
        np.testing.assert_array_equal(r['doc'],[1])
        np.testing.assert_array_equal(r['positions'],[1,3])
        self.assertEqual(r['ref'][0],1)

    def test_temporal_tie_breaking(self):
        seen=np.array([1,0,3]);t=np.array([7,7,9,4])
        a=document_rank(seen,t,np.array([8,3,1,0]),np.array([[4,5],[4,1],[9,9],[2,0]]))
        np.testing.assert_array_equal(a,[1,0])

    def test_zero_information(self):
        x=np.zeros((5,4,6));p=np.ones((5,2))*.5
        np.testing.assert_equal(weight(x),0.)
        beta=fit(x,weight(x),p,np.ones(5,int))
        np.testing.assert_equal(scale(x,beta),0.)

    def test_identity_and_sign(self):
        y=np.array([0,1,1,0]*8);p=np.ones((32,2))*.5
        x=(y*2.-1)[:,None,None]*np.ones((32,1,4))
        u=np.concatenate([x,x,x,np.zeros_like(x)],1)
        w=weight(u);np.testing.assert_equal(w[:,0],1.)
        beta=fit(u,w,p,y)
        np.testing.assert_allclose(beta,fit(x,weight(x),p,y))
        step=scale(100.*u,beta)
        self.assertLessEqual(abs(step).max(),MAXIMUM+1.e-10)
        np.testing.assert_equal(step[:,0].argmax(1),y)
        np.testing.assert_equal(step[:,-1],0.)
        np.testing.assert_allclose(scale(-x,beta),-scale(x,beta))

    def test_two_stage_credit(self):
        scores=np.array([[0,3,4,3.],[1,2,0,5]])
        out=evidence(dict(brier=scores,net=scores*0,active=scores!=0.),list(range(4)))
        self.assertEqual(out['subject']['gain']+out['phrase']['gain'],7.)
        # An unexecuted order is not feedback about a completed search.
        out=evidence(dict(brier=scores,net=scores*0,active=scores!=0.),[0,-1,-1,-1])
        self.assertNotIn('phrase',out)


if __name__=='__main__':unittest.main()
