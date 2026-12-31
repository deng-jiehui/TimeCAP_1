"""Deterministic CPU checks of counterfactual choices. Synthetic labels only."""
import unittest
from value_actions import np,choose,execute,WRITER,A,F,I,SEEDS,FIELDS
from value_lessons import curriculum,contrasts
from value_trees import predict,flatten
from value_moments import fit_ensemble
from test_value import TestControls as Setup


class TestIncentives(unittest.TestCase):
    def setUp(self):
        stub=Setup()
        stub.setUp()
        self.z=stub.z
        self.z['title']=self.z['title'][:,:,::-1]
        self.v=np.ones((*stub.v.shape,len(FIELDS)))

    def test_bad_better_than_bad_still_costs(self):
        r=dict(keys=['A','B','stop'],distinct=True,gains=[-.23,-.05,0.],id='fake')
        pairs=contrasts(r,r['gains'],'joint')
        self.assertEqual([(a['win'],a['lose'])for a in pairs],[('B','A'),('stop','A'),('stop','B')])
        self.assertEqual(contrasts(r,[0.,0.,0.],'joint'),[])
        self.assertEqual(contrasts(r,[0.,0.,0.],'topic'),[])
        r.update(keys=['B','B','stop'],gains=[-.05,-.05,0.],distinct=False)
        _,status=curriculum([r],'joint',SEEDS[0])
        self.assertEqual(status['pairs'],{'stop':1})

    def test_two_actions(self):
        z=self.z
        v=self.v
        v[:,::2,:,A]=-2
        v[:,:,3,F]=.2
        request=choose(v,WRITER)
        self.assertTrue((request[:,::2]==-1).all()and(request[:,1::2]==2).all())
        ret=execute(z,request,v)
        self.assertTrue(np.all(ret['observed']==(request>=0)))
        self.assertTrue(np.all(ret['step'][:,1::2]>0))
        self.assertTrue(np.array_equal(ret['p'][:,::2],z['p'][:,::2]))
        v[:,:,:,A]=-1
        keep=execute(z,request,v)
        self.assertTrue(np.any(keep['observed']))
        self.assertTrue(np.array_equal(keep['p'],z['p']))
        self.assertTrue(np.array_equal(keep['pred'],z['pred']))

    def test_unchosen_invariance(self):
        z=self.z
        v=self.v
        idx=choose(v,WRITER)
        base=execute(z,idx,v)
        for k in (0,1,3):
            v[:,:,k,A]=-100.
            z['doc'][:,k]=''
            z['body'][:,k]=0.
        after=execute(z,idx,v)
        for key in base:np.testing.assert_array_equal(base[key],after[key])
        z['doc'][:,2]=''
        out=execute(z,idx,v)
        np.testing.assert_array_equal(out['p'],z['p'])
        self.assertFalse(np.any(out['step']))

    def test_new_word_evaluation(self):
        rng=np.random.default_rng(SEEDS[-1])
        x=rng.normal(size=(400,8))
        reg=fit_ensemble(x,rng.normal(size=(400,7)),SEEDS[0])
        u=rng.normal(size=(93,8))
        np.testing.assert_array_equal(reg.predict(u),predict(flatten(reg),u))


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TestIncentives)
    raise SystemExit(0 if unittest.TextTestRunner().run(suite).wasSuccessful() else 1)
