"""Mechanical checks with synthetic reports and outcomes only."""
import unittest
from datetime import timedelta
from value_pricewire import (DAY,date,datetime,ZONE,np,events,story,reports,stack,HEADLINES,LIMIT)
from value_wirelearn import conditional,association,correlations,K


class DailyArchive(unittest.TestCase):
    def setUp(self):
        self.now=int(datetime(2020,12,29,12,tzinfo=ZONE).timestamp())
        self.feed=[dict(field='cpi',actual=i==3,value=i*.1,period='2020-12-01',time=self.now+k*DAY)
                       for i,k in enumerate([0,1,6,14])]
        self.at=lambda cuts:stack(np.array(cuts),reports(np.array(cuts),self.feed))

    def test_no_current_or_future(self):
        a=self.at([self.now,self.now+1,self.now+DAY+1])
        self.assertFalse(np.isfinite(a['x'][0]).any())
        self.assertEqual(a['row'][1,0],1)
        self.assertEqual(a['other'][1,1],0)
        self.assertEqual(a['bill'][2,1],2)
        self.assertAlmostEqual(a['x'][2,1],.1)
        self.assertEqual(a['row'][2,1],2)
        self.assertEqual(a['other'][2,1],1)

    def test_known_final_only_after_publication(self):
        a=self.at([self.now+6*DAY+1,self.now+14*DAY,self.now+14*DAY+1,self.now+14*DAY+LIMIT+1])
        self.assertAlmostEqual(a['x'][0,3],.2)
        self.assertTrue(np.isnan(a['x'][1,5]))
        self.assertTrue(np.isnan(a['x'][2,3]))
        self.assertAlmostEqual(a['x'][2,5],.1)
        self.assertEqual(a['other'][2,5],3)
        self.assertTrue(np.isnan(a['x'][3,5]))

    def test_future_invariance(self):
        times=np.arange(self.now,self.now+14*DAY+1,DAY)
        u=self.at(times)
        self.feed[-1]['value']=99
        v=self.at(times)
        for k in u:np.testing.assert_equal(u[k],v[k])


class AdditionalEvidence(unittest.TestCase):
    def test_common_support(self):
        x=np.arange(2*K,dtype=float)
        a=np.column_stack([x,3*x-2.,np.sign(x%2-.5)])
        ok=np.ones_like(a,bool);ok[0,0]=False
        u,good=conditional(a,ok,0)
        self.assertFalse(good[0].any())
        np.testing.assert_allclose(u[:,:2],0.,atol=1.e-9)
        a[0,:]=1.e10
        np.testing.assert_equal(u,conditional(a,ok,0)[0])
        self.assertGreater(np.linalg.norm(u[:,2]),1.)

    def test_partial(self):
        i=np.arange(4*K)
        x=np.column_stack([i,2*i+1.,i%2])
        ok=np.ones_like(x,bool)
        p=x[:,2]*.6+.2
        y=np.stack([1-p,p],1)
        cor,eligible,n=correlations(x,ok,y,0)
        self.assertListEqual(eligible.tolist(),[False,False,True])
        np.testing.assert_allclose(cor[:2],0.,atol=1.e-7)
        self.assertGreater(cor[2,1,0],.98)
        self.assertAlmostEqual(cor[2,0,1],-cor[2,1,0])
        self.assertEqual(n.min(),len(i))


if __name__=='__main__':unittest.main()
