import unittest
from value_comparables import (np,SEED,shared,ALLOWED,FIELDS,WINDOW)
from value_redelivery import (parse,failure,OUTSIDE,METER,TARGET,NOTHING,COPY,HOLD,FAILED)


class TestComparables(unittest.TestCase):
    def test_common_restriction(self):
        g=np.random.default_rng(SEED)
        fund=g.uniform(1.,10.,(2,3,WINDOW,5));index=g.uniform(1.,10.,(2,WINDOW,4))
        mask=np.ones((2,WINDOW),bool)
        fund[0,0,4,4]=np.nan
        index[1,18,0]=np.nan
        a,w,use=shared(fund,index,mask)
        self.assertEqual(a.shape,(2,4,len(FIELDS)))
        self.assertNotIn('turnover',ALLOWED)
        self.assertFalse(use[0,4]or use[1,18])
        self.assertEqual(int(use.sum()),2*WINDOW-2)
        index[0,4,:]=100000.
        fund[1,:,18,:]=123456.
        b,v,_=shared(fund,index,mask)
        np.testing.assert_equal(a,b);np.testing.assert_equal(w,v)
        self.assertTrue((w[:,0,0]==w[:,-1,0]).all())

    def test_invalid_response(self):
        a=['one record | one field','another record | one field']
        self.assertEqual(parse(a[0],a),(COPY,0))
        self.assertEqual(parse(a[1],a),(COPY,1))
        self.assertEqual(parse('  STOP ',a),(HOLD,NOTHING))
        self.assertEqual(parse('one field',a),(FAILED,NOTHING))
        self.assertEqual(parse(a[1],a+a),(FAILED,NOTHING))

    def test_failed_only(self):
        m=dict(status=OUTSIDE,literal=-1,terms='an additional source')
        r=m|dict(terms='request for a correction')
        self.assertEqual(failure(m,r),(METER,m['terms']))
        self.assertEqual(failure(m|dict(literal=0),r),(TARGET,r['terms']))
        self.assertEqual(failure(m|dict(status=HOLD),r|dict(literal=1)),('',''))

if __name__=='__main__':unittest.main()
