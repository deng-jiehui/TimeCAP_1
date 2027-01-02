import unittest
from value_routeattribution import design,PARTS,np,name


class RoutingTests(unittest.TestCase):
    def test_complete_and_conserved(self):
        rows,weights=design()
        self.assertEqual(len(set(rows)),64)
        self.assertEqual(rows[0],'mm_mm_0')
        self.assertEqual(rows[-1],'aa_aa_3')
        y=np.random.default_rng(31).normal(size=(64,9))
        effects={k:v@y for k,v in weights.items()}
        combined=effects['retrieved']+effects['interpretation']+effects['last']
        np.testing.assert_allclose(combined,y[-1]-y[0],atol=1.e-12)
        np.testing.assert_allclose(sum(effects[k]for k in PARTS),combined,atol=1.e-12)

    def test_separable_contributions(self):
        rows,weights=design()
        score={}
        for label in rows:
            mode,end=label.rsplit('_',1)
            score[label]=sum((i+1)*(x=='a')for i,x in enumerate(mode.replace('_','')))+(0,5,11,18)[int(end)]
        np.testing.assert_allclose([np.dot(weights[k],list(score.values()))for k in PARTS],range(1,8))

    def test_parallel_interaction(self):
        rows,weights=design()
        score=[int(r.startswith('a')and r.endswith('3'))for r in rows]
        np.testing.assert_allclose([np.dot(weights[k],score)for k in PARTS],[.5,0,0,0,0,0,.5],atol=1.e-14)

    def test_no_transfer_from_constant(self):
        rows,weights=design()
        for k,v in weights.items():
            self.assertAlmostEqual(sum(v),0)
            self.assertEqual(len(v),len(rows))


if __name__=='__main__':unittest.main()
