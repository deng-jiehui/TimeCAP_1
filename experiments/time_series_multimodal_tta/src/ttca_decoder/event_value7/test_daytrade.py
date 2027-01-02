"""Rules consume the price and the proposal before the search, never the response."""
import unittest
from value_daytrade import (np,OPTIONS,STATIC,FIXED,WHOLE,THEME,CLAUSE,COLD,REPEAT,BORROW,TRAINED_TOPIC,
  TRAINED_WORDS,rank,authorized,price,mask,fraction,ENOUGH,FULL,BROAD,MATCH,PEER,INTEGRATE,REPLACE,
  INDEPENDENT,SUPPLEMENT,IMPOSE,REPLAY,AUTOALL,DESIGN,MUST,VALID,CHECK,CELLS)


def row(pos,n=ENOUGH):
    v=np.ones((n,3))
    return dict(active=v>0,key=np.full_like(v,'ok',dtype='U2'),sign=pos*v,numerator=.25*v,denominator=v)


class Pricing(unittest.TestCase):
    def test_fraction(self):
        v=row(1)
        a=fraction([v],4)
        np.testing.assert_equal(a,np.tile([0.,.25],(4,1)))
        v['numerator'][:,1:]=900.
        np.testing.assert_equal(fraction([v],4),a)
        np.testing.assert_equal(fraction([row(1,ENOUGH-1)],4),0.)
        np.testing.assert_equal(fraction([row(-1),v],4),.25)

    def test_negative(self):
        v=row(1)
        v['numerator'][:]=-8.
        np.testing.assert_equal(fraction([v],4),0.)
        v['numerator'][:]=5.
        np.testing.assert_equal(fraction([v],4)[:,1],1.)

    def test_stop(self):
        ok=np.ones((2,len(OPTIONS)),bool);ok[1]=False
        p=np.zeros_like(ok,float)
        v=rank(ok,p,p)
        for k in (FULL,BROAD,PEER,SUPPLEMENT,INTEGRATE):np.testing.assert_equal(v[k],-1)
        self.assertEqual(v[MUST][0],OPTIONS.index(WHOLE))
        self.assertEqual(v[AUTOALL][0],0)
        self.assertFalse(authorized(v,2)[1].any())
        self.assertTrue(all(z[1]<0 for z in v.values()))

    def test_budget(self):
        ok=np.ones((4,len(OPTIONS)),bool)
        p=np.zeros_like(ok,float)
        i=OPTIONS.index(WHOLE)
        p[:,i]=[2.,2.,1.,0.]
        p[:,2]=[0.,1.,1.,1.]
        fallback=np.zeros_like(p)
        fallback[:,1]=2.
        v=rank(ok,p,fallback)
        np.testing.assert_equal(v[FULL],[i,i,i,-1])
        np.testing.assert_equal(v[INTEGRATE],[i,i,2,2])
        np.testing.assert_equal(v[PEER],[1,2,2,-1])
        np.testing.assert_equal(v[INDEPENDENT],[-1,2,2,-1])
        np.testing.assert_equal(v[REPLACE],[1,2,2,2])
        np.testing.assert_equal(v[SUPPLEMENT],[i,2,2,2])
        np.testing.assert_equal(v[MATCH[FIXED]],[0,0,0,-1])
        np.testing.assert_equal(v[DESIGN['submitted'][3]],v[FULL])

    def test_missing(self):
        offer=[dict.fromkeys(OPTIONS,'x')for _ in range(3)]
        for j,k in enumerate([WHOLE,COLD]):
            for u in (k,TRAINED_TOPIC,TRAINED_WORDS):offer[j][u]=''
        ok=mask(offer)
        p=np.ones_like(ok,float)
        v=rank(ok,p,p)
        np.testing.assert_equal(v[IMPOSE],[0,3,3])
        np.testing.assert_equal(v[REPLAY],[6,0,6])
        for i,k in enumerate(DESIGN['disclosure']):
            np.testing.assert_equal(v[k],[-1,-1,OPTIONS.index(CELLS['disclosure'][i])])
        np.testing.assert_equal(v[FULL],[-1,3,3])
        self.assertFalse((authorized(v,3)&~ok).any())


if __name__=='__main__':unittest.main()
