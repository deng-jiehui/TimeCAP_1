import unittest
from value_switchcredit import np,effect,grids


class TestCrossOver(unittest.TestCase):
    def test_pure_reader(self):
        np.testing.assert_allclose(effect(np.array([2.,1.,2.,1.])),[0.,1.,0.,1.,0.,0.])

    def test_pure_material(self):
        np.testing.assert_allclose(effect(np.array([2.,2.,1.,1.])),[1.,0.,0.,1.,1.,1.])

    def test_interaction(self):
        s=np.array([[1.,0.,0.,0.],[-1.,0.,0.,0.]])
        e=effect(s)
        np.testing.assert_allclose(e[0],[.5,.5,1.,1.,0.,1.])
        np.testing.assert_allclose(e[0],-e[1])

    def test_unsupported_terms_only_in_crosses(self):
        a,b,c,d=grids()
        for x,y in [(a,c),(b,d)]:
            self.assertEqual(x[0::3],y[0::3])
            self.assertTrue(all(y[i]==x[i]+'_zero'for i in (1,2)))
