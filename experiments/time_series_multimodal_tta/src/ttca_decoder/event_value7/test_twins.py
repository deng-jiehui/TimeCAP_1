"""Analytic nulls for the conditional reader and the time-filtered choice of past releases."""
from value_twins import np,standard,predict,MIN
from value_editions import latest,fixed,old
from value_contest import arrays,alternatives
from value_questionset import alternatives as focuses
from unittest.mock import patch
import unittest


class Twin(unittest.TestCase):
    def test_unseen(self):
        observations=[dict(a=float(i%2),b=1.)for i in range(MIN+1)]
        self.assertIsNone(standard([dict(a=1.)for r in observations],[dict(a=0.)]))
        earlier=[dict(a=float(i%2))for i in range(MIN-1)]
        self.assertIsNone(standard(earlier,[dict(a=0.)]))
        p=np.full((len(observations),2),.5)
        a,keys=predict(observations,p,np.arange(len(p))%2,np.ones(len(p)),
                       [dict(b=0.),dict(a=1.),dict(unobserved=1.)],p[:3])
        self.assertEqual(keys,['a'])
        np.testing.assert_array_equal(a['observed'],[False,True,False])
        for k in ('level','contrast','residual'):
            self.assertTrue((a[k][[0,2]]==0.).all())
            self.assertGreater(a[k][1,1],a[k][1,0])

    def test_issuance(self):
        z=dict(ids=np.arange(3),times=np.array([15,15,30]),p=np.ones((3,3,2))*.5)
        x=dict(ref=np.array(['a','b','c','d']),when=np.array([7,11,13,25]),i=np.array([0,0,1,2]),
             d=np.array([[0.,2.],[1.,1.],[0.,1.],[1.,0.]]))
        np.testing.assert_array_equal(latest(z,x),[1,2,3])
        a=old(z,fixed(z,x,'d'))
        np.testing.assert_array_equal(a['previous'],[[0.,0.],[0.,0.],[0.,1.]])
        np.testing.assert_array_equal(a['matched'],[[0.,0.],[0.,0.],[1.,0.]])

    def test_dynamic_class_count(self):
        self.assertEqual(focuses(['not','yes']),(1,))
        self.assertEqual(focuses(['less','same','more']),(0,1,2))
        self.assertEqual(arrays([], [{},{}], [1,2])['article'].shape,(2,0))

    def test_stop(self):
        offer=dict(title='old',issuer='A',focus=1,task='question',fields='capacity',
                   queries=dict(ask=['stop',''],probe=['search','new demand']))
        fixture={'question':dict(classes=['low','high'],question='Is demand high?')}
        with patch('value_contest.SPEC',fixture),patch('value_questionset.SPEC',fixture):
            flows=alternatives(offer)
            self.assertEqual(flows['attach'],('stop',''))
            self.assertEqual(flows['probe'][1],'new demand')
            self.assertEqual(flows['automatic'][1],'Is demand high? old')


if __name__=='__main__':unittest.main()
