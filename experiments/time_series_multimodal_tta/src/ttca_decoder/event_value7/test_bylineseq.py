"""Posterior calibration, future blindness and a test that masked estimates do not use reading values."""
import unittest
import numpy as np
from value_bylineseq import learn,offset,META,TIME,SURPRISE,PUB,standard,metadata,EMPTY,DESK,CROWD
from value_actionloss import infer


class Byline(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(2026)
        self.y=rng.integers(0,3,53)
        self.p=rng.dirichlet(np.ones(3),53);self.u=rng.dirichlet(np.ones(3),11)

        def group(n):
            met=rng.normal(size=(n,7,4))
            site=np.where(met[:,:,0]>0,'report','press')
            body=rng.normal(size=(n,7))
            return met,site,body
        self.h=group(53);self.a=group(11)

    def test_univariate_clock_reduces_to_old_reader(self):
        v=learn(self.p,self.y,self.h,self.u,self.a)[TIME]
        b=infer(self.p,self.y,self.h[0][:,:,2],self.u,self.a[0][:,:,2])
        np.testing.assert_array_equal(v[1],b[1])
        np.testing.assert_allclose(v[0],b[0],atol=1.e-10)

    def test_corrupted_old_and_new_content_cannot_change_title_readout(self):
        r=learn(self.p,self.y,self.h,self.u,self.a)
        g=lambda x:(x[0],x[1],np.full_like(x[2],np.nan))
        q=learn(self.p,self.y,g(self.h),self.u,g(self.a))
        np.testing.assert_allclose(r[META][0],q[META][0],atol=1.e-13)
        self.assertFalse(q[SURPRISE][1].any())
        self.assertFalse(q[SURPRISE][0].any())

    def test_issuers_and_normalization_never_fit_on_future(self):
        x=learn(self.p,self.y,self.h,self.u,self.a)
        q=learn(self.p,self.y,self.h,self.u[:2],tuple(v[:2]for v in self.a))
        for k in x:np.testing.assert_allclose(x[k][0][:2],q[k][0],atol=1.e-12)

    def test_title_requires_neither_body_size_nor_opinion(self):
        d=dict(at=np.array([[90,96]]),id=np.array([[0,82]]),span=np.array([[10,40]]),
              hit=np.array([[True,True]]),bill=np.array([[1,5]]))
        keys=[dict(channel=DESK,words=['wind']),dict(channel=CROWD)]
        def read(ids,w,mode):
            self.assertEqual(mode,'title')
            return np.asarray([[3]])
        x,g=metadata(keys,np.array([100]),d,dict(publisher=np.array(['local'])),read)
        self.assertEqual(g[0,0],'local')
        self.assertTrue(np.isnan(x[0,1,0]))
        self.assertAlmostEqual(x[0,0,0],np.log1p(3/1.1))


if __name__=='__main__':
    unittest.main()
