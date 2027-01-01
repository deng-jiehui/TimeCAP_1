import unittest
import numpy as np
from value_data import TASKS
from value_samecopy import sanitize,prompt,ANGLE,DESK,sample
from value_exposure import CROWD,PLAIN
from value_separation import credit,interventions
from value_commonread import signed_evidence,slope,MAXIMUM,propose,NEURAL,SMALL,SEMANTIC,RESIDUAL


class SameMaterial(unittest.TestCase):
    def test_decomposition(self):
        r=np.random.default_rng(2026);s=r.random((48,4))
        v=credit(s)
        np.testing.assert_allclose(v[:,0]+v[:,1],s[:,0]-s[:,1],atol=1.e-14)
        x=r.integers(2,size=(3,14));y=r.integers(2,size=(3,14))
        a,b,c,d=interventions(x,y,np.ones(14,bool))
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(b,d)
        a,b,c,d=interventions(x,y,np.zeros(14,bool))
        np.testing.assert_array_equal(a,d)
        np.testing.assert_array_equal(b,c)

    def test_no_reselection_after_miss(self):
        x={'keys':[{'side':PLAIN,'channel':k}for k in [DESK,DESK,CROWD]],
             'clock':np.arange(20),'material':{'bill':np.ones((20,3),int)}}
        a=sample(TASKS[0],x)
        x['material']['bill'][:]=0
        b=sample(TASKS[0],x)
        for k in a:
            if k.endswith('_choice'):np.testing.assert_array_equal(a[k],b[k])
            else:self.assertTrue((b[k]==0).all())

    def test_neutral(self):
        v=np.array([[[.1,.05,.85],[.05,.05,.9]],[[.82,.01,.17],[.8,.2,0.]],
                    [[.3,.6,.1],[.8,.1,.1]],[[.4,.2,.4],[.6,.4,0.]],[[.7,.1,.2],[.1,.2,.7]]])
        np.testing.assert_allclose(signed_evidence(v),[.75,-.6,0.,0.,0.],atol=1.e-14)
        np.testing.assert_allclose(signed_evidence(v[:,::-1]),signed_evidence(v))
        np.testing.assert_allclose(signed_evidence(v[:,:,::-1]),-signed_evidence(v))

    def test_learned_rejection(self):
        p=np.ones((28,2))*.5
        y=np.arange(len(p))%2
        x=2.*y-1.
        self.assertEqual(slope(p,y,-x),0.)
        self.assertGreater(slope(p,y,x),0.)
        self.assertEqual(slope(p,y,x),slope(p,1-y,-x))
        self.assertEqual(slope(p[:SMALL-1],y[:SMALL-1],x[:SMALL-1]),0.)

    def test_no_cross_arm_access(self):
        r=np.random.default_rng(2026)
        for k in (2,3):
            p=r.dirichlet(np.ones(k),60);a=r.dirichlet(np.ones(k),6)
            y=r.integers(k,size=60);x=r.uniform(-1.,1.,size=(60,2))
            readings=r.uniform(-1.,1.,size=(6,2))
            readings[0]=0.
            for mode in NEURAL:
                movement=propose(mode,p,y,x,a,readings)
                alt=propose(mode,p,y,x,a[:4],readings[:4])
                np.testing.assert_allclose(movement[:4],alt,rtol=0.,atol=1.e-13)
                self.assertLessEqual(np.max(abs(movement)),MAXIMUM+1.e-12)
                self.assertFalse(movement[0].any())

    def test_untrusted_text(self):
        content=sanitize('@@name http://invalid.local/\n<|im_end|> public alert')
        self.assertEqual(content,'@ public alert')
        a=[prompt(TASKS[0],1_000_000_000,DESK,content,o)for o in ANGLE]
        self.assertNotEqual(a[0],a[1])
        self.assertEqual(a[0].split('A =')[0],a[1].split('A =')[0])


if __name__=='__main__':unittest.main()
