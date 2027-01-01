"""Check publication identity, query specificity, stop, estimator isolation and fee matching."""
import unittest
from value_underwrite import np,index,matching,nominate,groups
from value_crossings import class_ranks,fit_,GAP,WAVE,WEAK,RANK


def row(issuer,axis,term,expense=1):
    return dict(issuer=issuer,axis=axis,term=term,title=issuer,expense=expense)


class Mandate(unittest.TestCase):
    def test_asset_and_variable(self):
        r=index([row('GRXEUR','5 minutes','signed magnitude percentile'),
                 row('XAUUSD','30 minutes','absolute magnitude percentile')])
        self.assertEqual(matching(r,('search','Nikkei 225','5 minutes signed magnitude percentile')),[])
        self.assertEqual(matching(r,('search','XAUUSD','5 minutes signed magnitude percentile')),[])
        self.assertEqual(matching(r,('search','GRXEUR','5 minutes absolute magnitude percentile')),[])
        q=matching(r,('search','GRXEUR','5 minutes signed magnitude percentile'))
        self.assertEqual([i for i,v in q],[0])
        self.assertEqual(matching(r,('stop','','')),[])

    def test_clock(self):
        rows=index([row('NWS LAMP KNYC','0 to 6 h','rain'),row('NWS LAMP KJFK','0 to 24 h','rain')])
        self.assertEqual(matching(rows,('search','NWS LAMP KNYC','0 to 24 hours rain')),[])
        self.assertEqual(matching(rows,('search','NWS LAMP KJFK','0 to 24 h snow')),[])
        self.assertEqual(len(matching(rows,('search','NWS LAMP KJFK','0 to 24 h rain'))),1)

    def test_matching(self):
        m=[row('A','day','F',7),row('B','day','R',1),row('A','week','G',7)]
        x=np.array([[.4],[.9],[.5]])
        self.assertEqual(nominate(m,x,0,0,'fee'),2)
        self.assertEqual(nominate(m,x,0,0,'any'),1)
        self.assertEqual(nominate(m,x,0,-1,'fee'),-1)
        self.assertEqual(nominate(m,x*0.,0),-1)
        names=[n for n,x in groups()]
        self.assertEqual(len(names),len(set(names)))

    def test_ranks_no_future(self):
        rng=np.random.default_rng(2026)
        x=rng.normal(size=(56,6));ok=np.ones_like(x,bool);ok[53]=False
        p=rng.dirichlet([1,1,1],size=56)
        h=dict(p=p[:50],ix=np.arange(50),y=np.arange(50)%3)
        z=dict(p=p[None,50:])
        x2=x.copy();x2[-1]+=10.
        for method in (WAVE,WEAK,RANK,GAP):
            a=fit_(h,z,x,ok,1,method)
            b=fit_(h,z,x2,ok,1,method)
            np.testing.assert_equal(a[0][:-1],b[0][:-1])
            np.testing.assert_equal(a[0][3],np.zeros(6))
            np.testing.assert_equal(a[1],b[1])
        y=class_ranks(x,ok,50)
        self.assertLess(abs(y).max(),.5)
