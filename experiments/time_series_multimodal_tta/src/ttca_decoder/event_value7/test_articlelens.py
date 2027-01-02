import unittest
import numpy as np
from scipy.sparse import csr_matrix
import value_articlelens as d
from value_articleunits import targets,bins,ranges
from value_articlerole import role
from value_dispatchfile import issued,BUCKET,HOLD,OFFSETS


class NewsStudy(unittest.TestCase):
    def test_distinct_roles(self):
        q=['left','right','silver']
        self.assertEqual(role('SILVER.',q),('ok','silver'))
        self.assertEqual(role('STOP',q),('stop',''))
        self.assertEqual(role('red',q),('invalid',''))
        self.assertEqual(role('silver left',q),('invalid',''))

    def test_sorted_terms(self):
        m={'col':{'one':1,'x':0},'body':csr_matrix([[0,9],[1,3],[2,0]])}
        a=targets(m,['one','absent','x'])
        self.assertTrue(a.has_canonical_format)
        np.testing.assert_equal(a.toarray(),[[9,0,0],[3,0,1],[0,0,2]])

    def test_overlapping_periods(self):
        a=ranges(np.array([0,1,0,2]),np.array([2,2,0,4]),5)
        np.testing.assert_equal(a.toarray(),[[1,1,0,0,0],[0,1,0,0,0],[0,0,0,0,0],[0,0,1,1,0]])

    def test_dropped_television(self):
        x=bins(b'1\tABC\t0030\tabc\t3\n1\tABC\t0000\tabc\t2\n',1,{b'abc':0})
        self.assertEqual(x,{0:[(0,2)]})

    def test_press_unit(self):
        data=[np.array([0,5]),np.array([1,5]),np.array([1,4])]
        x=d.relation(data,0,1,np.array([0,3]),np.array([3,6]),[np.arange(6)])
        np.testing.assert_equal(x[d.ANY],[2,2])
        np.testing.assert_equal(x[d.TWO],[1,1])
        np.testing.assert_equal(x[d.EACH],[1,1])
        np.testing.assert_equal(x[d.WHOLE],[0,0])
        np.testing.assert_equal(x[d.JOINT],[0,1])
        np.testing.assert_equal(x[d.IDF],[1,1])
        np.testing.assert_allclose(x[d.EXPECTED],[1/3,2/3])
        np.testing.assert_equal(x[d.SHIFT],[1,0])

    def test_refusal_is_not_a_query(self):
        x=d.relation([np.arange(3),np.arange(3)],-1,1,np.array([0]),np.array([3]),[np.arange(3)])
        self.assertEqual(x[d.JOINT][0],0)
        self.assertEqual(x[d.TWO][0],3)
        self.assertEqual(x[d.SCORE][0],0)

    def test_margin_control(self):
        rng=np.random.default_rng(2026)
        for n in range(1,31):
            block=rng.integers(3,size=n)
            strata=[np.flatnonzero(block==j)for j in range(3)]
            first=rng.integers(0,n+1,size=9);end=np.maximum(first,rng.integers(0,n+1,size=9))
            a,b=[rng.choice([False,True],size=n)for _ in range(2)]
            e,v,x=d.randomized(first,end,np.flatnonzero(a),np.flatnonzero(b),strata)
            for j,(l,r)in enumerate(zip(first,end)):
                z=0;mu=0
                for band in strata:
                    ix=band[(band>=l)&(band<r)]
                    if len(ix):
                        z+=np.sum(np.roll(a[ix],len(ix)//2)&b[ix])
                        mu+=a[ix].sum()*b[ix].sum()/len(ix)
                self.assertEqual(x[j],z)
                self.assertAlmostEqual(e[j],mu)
                self.assertGreaterEqual(v[j],0)

    def test_news_availability(self):
        for offset in OFFSETS:
            for cut in [1700000000,1680000000,1710000001]:
                a=issued(cut,offset)
                self.assertEqual(a%BUCKET,0)
                self.assertTrue(a+HOLD+offset<cut<=a+HOLD+offset+BUCKET)


if __name__=='__main__':unittest.main()
