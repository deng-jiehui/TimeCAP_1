import unittest
import numpy as np
import value_queryscope as q
import value_asksource as a
import value_queryreceipt as r


class CandidateLedger(unittest.TestCase):
    def test_same_order_only(self):
        i=dict(ids=np.arange(3),gain=np.ones((3,2)),fitted=np.ones((2,2)))
        j=dict(ids=np.arange(3),gain=np.ones((3,1)),fitted=np.ones((1,2)))
        h=q.append(i,j)
        self.assertEqual(h['gain'].shape,(3,3));self.assertEqual(h['fitted'].shape,(3,2))
        with self.assertRaises(AssertionError):q.append(i,j|dict(ids=np.arange(3)[::-1]))

    def test_offsets(self):
        def one(name):
            return dict(fields=[dict(metric=name,source='x')],actions=[dict(measure=0)])
        joined=q.join(one('earlier'),one('later'),0)
        self.assertEqual(joined['actions'][1]['measure'],1)
        self.assertEqual(joined['fields'][1]['local'],0)
        with self.assertRaises(AssertionError):q.join(one('same'),one('same'),0)

    def test_dynamic_codes_and_discovery(self):
        self.assertEqual(a.parse('S4 radar growth','S',[1,4]),('ok',4,'radar growth'))
        self.assertEqual(a.parse('S4 radar growth','M',[4])[0],'malformed')
        self.assertEqual(a.parse('M4 radar growth','M',[1])[0],'unknown')
        self.assertEqual(a.parse('NEW another question','M',[1]),('discover',-1,'another question'))
        self.assertEqual(a.parse('M4 STOP','M',[4])[0],'malformed')
        self.assertEqual(a.parse('STOP','M',[])[0],'stop')

    def test_blind(self):
        m=np.eye(3);v=np.array([.3,.2,.5])
        self.assertEqual(r.nearest(m,v,[0,1,2]),2)
        self.assertEqual(r.nearest(m,v,[1,0]),0)
        self.assertEqual(r.nearest(m,v,[]),-1)

    def test_success_never_rewritten(self):
        self.assertEqual(r.repaired(dict(intended=-1),0,r.CORRECT),('not_requested',''))
        self.assertEqual(r.repaired(dict(intended=0,valid=True,terms='genuine term'),0,r.CORRECT),
                         ('unchanged','genuine term'))

if __name__=='__main__':
    unittest.main()
