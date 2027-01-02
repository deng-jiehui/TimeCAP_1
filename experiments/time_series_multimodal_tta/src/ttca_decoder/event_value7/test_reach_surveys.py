import unittest
from unittest.mock import patch
import numpy as np
import value_reachcontrast as concept
import value_reachread as reader
from value_reachmenu import identity,ranked


class BreadthMethods(unittest.TestCase):
    def test_one_issuer_cannot_count_as_two(self):
        x=np.array([[1.,np.nan],[.25,.75],[np.nan,np.nan]])
        v,n=concept.avg(x,1)
        np.testing.assert_allclose(v,[1.,.5,np.nan])
        np.testing.assert_equal(n,[1,2,0])

    def test_event_measurements_and_absence(self):
        x=np.array([[1.,0.,np.nan],[.50,.30,.20],[0.,np.nan,.40]])
        w=np.array([[.5,-.5,0.],[0.,.75,.25]])
        v=reader.event(x,w)
        np.testing.assert_allclose(v,[[.5,np.nan],[.1,.275],[np.nan,np.nan]])
        for i in range(len(w)):np.testing.assert_allclose(v[:,i],concept.projection(x,w[i]))

    def test_contrast_symmetry(self):
        raw={'yes':np.array([.9,.6,.55]),'no':np.array([.7,.8,.55])}
        mask=np.array([True,True,False])
        with patch.object(concept,'vectors',return_value={}),patch.object(
              concept,'similarities',side_effect=lambda t,k,_:raw[k]):
            a=concept.terms('t','yes','no',mask)
            b=concept.terms('t','no','yes',mask)
            np.testing.assert_allclose(a,[.5,-.5,0.])
            self.assertEqual(identity(0,1,a,3),identity(1,0,b,3))
            self.assertFalse(concept.terms('t','yes','yes',mask).any())
            self.assertFalse(concept.terms('t','','no',mask).any())

    def test_historical_order(self):
        self.assertEqual(ranked(dict(valid=[True,False,True],gain=[0,10,3])),[2,0])
        self.assertIsNone(identity(1,0,[0,0],1))
        self.assertIsNone(identity(0,1,[1,0],-1))

    def test_regular_counterpart(self):
        c=np.array([[.6,-.3,.9],[.3,-.2,-.9]])
        w=concept.numerical(c,np.array([True,True,True]),1)
        np.testing.assert_allclose(w,[.6,-.4,0.])
        np.testing.assert_allclose(concept.numerical(-c,np.ones(3,bool),1),-w)

    def test_predictions_do_not_require_future_observation(self):
        n=160;p=np.ones((n,2))*.5
        x=np.tile([-1.,1.],n//2)[:,None]
        y=(x[:,0]>0).astype(int)
        q=p[:3]
        unit=np.array([[-1.,1.]])
        u=np.array([[.5],[np.nan],[-.5]])
        v,active=reader.bridge(p,y,q,x,x,u,unit)
        self.assertTrue(v[0,0,1]>0 and v[2,0,1]<0)
        self.assertFalse(active[1,0])
        self.assertTrue(np.all(abs(v)<=reader.MAXIMUM))
        np.testing.assert_equal(v.sum(-1),0.)
        for h in (-x,np.full_like(x,np.nan),x*0.):
            v,active=reader.bridge(p,y,q,x,h,u,unit)
            self.assertFalse(v.any()or active.any())

    def test_skip_unpaid_receipts(self):
        z=dict(times=np.array([32,64]),ix=np.array([2,3]))
        forms=[dict(source=j,weight=[1.,0.])for j in (0,0,1)]
        mask=np.array([[1,1,0],[0,0,1]],bool)
        base=np.zeros((2,2,2,2))
        archive=dict(time=z['times'],first=np.array([[1,1],[1,0]],bool),when=np.full((2,2),12),
            through=np.array([7,11]),bill=np.ones((2,2),int))
        archive.update({reader.TRAINED:base+.5,reader.AVERAGE:base})
        with patch.object(reader,'aligned',return_value=np.array([0,1])),patch.object(
              reader,'archive',return_value=archive):
            a=reader.read_reports('t',z,forms,mask)
            self.assertEqual(a['purchases'],1)
            np.testing.assert_allclose(a['signal'],[[.5,.5,np.nan],[np.nan,np.nan,np.nan]])
            self.assertEqual(reader.read_reports('t',z,forms,~np.ones_like(mask))['purchases'],0)
            archive['when'][0,0]=32
            with self.assertRaises(AssertionError):reader.time_table('t',z,forms)


if __name__=='__main__':
    unittest.main()
