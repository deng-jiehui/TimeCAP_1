"""Free search, labeled prefixes, direction and named instrument integrity."""
import unittest
import numpy as np
import value_incrementbook as b
import value_incrementask as a
import value_incrementsearch as s


class Search(unittest.TestCase):
    def test_direction(self):
        p=np.tile([.51,.49],(3,1,1));q=np.tile([.35,.65],(3,1,1))
        z=dict(y=np.ones(1,int),p=p,pred=p.argmax(2),routine=q,initial=q.argmax(2),off=0*p,slope=0*p+1)
        x=np.array([[[-.2,.2],[0.,0.]]])
        h=b.pay(z,x);old=b.pay(z,x,True)
        np.testing.assert_array_equal(h['net'],[[1.,0.]])
        np.testing.assert_array_equal(old['net'],[[0.,0.]])
        self.assertGreater(h['brier'][0,0],0.)
        self.assertEqual(h['brier'][0,1],0.)
        self.assertLess(h['sign'][0,0],0.)
        self.assertGreater(old['sign'][0,0],0.)

    def test_stability(self):
        x=np.ones((a.ENOUGH,4));v=dict(brier=x,net=x,active=x)
        m={k:w.copy()for k,w in v.items()}
        m['net'][:,1]=-1.;m['active'][0,2]=0;m['brier'][:,3]=0.
        self.assertTrue(a.funds(v).all())
        np.testing.assert_array_equal(a.funds(v,m),[True,False,False,False])

    def test_future(self):
        with self.assertRaises(AssertionError):a.working('no_data',a.TRAIN,True)

    def test_substitution(self):
        rows=[dict(issuer=r,kind=s.OLDER)for r in ('NWS LAMP KSFO','IEM ASOS KSJC','VXX','SPY options')]
        tags=s.symbols(rows)
        self.assertIsNone(s.exact(tags,'overnight weather'))
        np.testing.assert_array_equal(s.exact(tags,'SFO LAMP rain'),[True,False,False,False])
        self.assertFalse(s.exact(tags,'SFO ASOS rain').any())
        valid=s.exact(tags,'SPY spread')
        self.assertEqual(s.rank(np.zeros(4),np.arange(4)[::-1],np.ones(4),valid),(3,0,3))

    def test_strikes(self):
        rows=[dict(issuer='SPY ETF vertical spread at +/-'+r+'% of spot',kind=s.NEWER)for r in ('0.5','1','2')]
        tags=s.symbols(rows)
        np.testing.assert_array_equal(s.exact(tags,'SPY spread ±0.5%'),[True,False,False])

    def test_ties(self):
        r=s.reciprocal(np.array([1.,5.,5.]))
        self.assertAlmostEqual(r[1],r[2])
        self.assertGreater(r[1],r[0])
        self.assertEqual(s.rank(np.zeros(5),np.ones(5),np.arange(5)),(4,4,0))
        self.assertEqual(s.rank(np.zeros(5),np.arange(5),np.zeros(5)),(-1,4,-1))

    def test_empty(self):
        row=s.assess({'choice':-1,'top':-1},2,-1,None,None)
        self.assertEqual((row['net'],row['active'],row['hit']),(0.,0,0))
        self.assertEqual(s.compact([row])['chosen'],0)

    def test_duplicate_terms(self):
        rows=[dict(topic=r,product='all')for r in ('rain','weather','rain rain')]
        terms=s.index(rows)
        one=s.lexical(terms,'rain',len(rows))
        many=s.lexical(terms,'rain rain rain',len(rows))
        self.assertGreater(one[2],one[1])
        np.testing.assert_array_equal(many,one)


if __name__=='__main__':unittest.main()
