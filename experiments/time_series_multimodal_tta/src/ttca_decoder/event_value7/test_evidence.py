"""No experimental outcomes. Validate issuer time slicing, feature geometry and anchored updates."""
from value_data import np,TASKS,SEED
from value_brief import brief,aviation,point,taf_token
from value_factmodel import measurements,objective,REG
from value_partial import solve,RIDGE
from scipy.sparse import csr_matrix
from value_soft import objective as utility
import torch
import unittest


class Evidence(unittest.TestCase):
    def setUp(self):
        self.origin=dict(cut=100,start=100,end=200)
        self.document=dict(uid='id',title='proposed',ts=90,issuer='source',url='https://invalid.example/',
                 stream='announced',content='raw',
                 spans=[dict(start=80,end=100,text='expired'),dict(start=150,end=210,text='active'),
                        dict(start=200,end=290,text='later')])

    def test_exact_period(self):
        hit=brief(self.origin,self.document)
        self.assertIn('active',hit['body'])
        self.assertNotIn('expired',hit['body'])
        self.assertNotIn('later',hit['body'])
        self.assertEqual(hit['explicit'],1)
        with self.assertRaises(AssertionError):brief(self.origin,dict(self.document,ts=100))
        self.assertIsNone(brief(self.origin,dict(self.document,spans=self.document['spans'][:1])))

    def test_public_codes(self):
        self.assertEqual(taf_token('-SHRA'),'light showers rain')
        self.assertEqual(taf_token('FZRA'),'freezing rain')
        self.assertFalse(taf_token('FM231300'))
        records=[dict(kind='Forecast',text=txt,start=t,end=None)for txt,t in (
            ('-DZ',20),('RA',100),('SN',207))]
        text=aviation(self.origin,dict(spans=records))
        self.assertIn('rain',text)
        self.assertNotIn('snow',text)
        self.assertNotIn('drizzle',text)

    def test_measurements(self):
        spans=[dict(field='POP 12HR',token=str(p),start=s,end=s+10)for p,s in [(99,90),(18,110),(72,190),(92,200)]]
        text=point(self.origin,dict(spans=spans))
        response=measurements(text)
        self.assertAlmostEqual(response['percent precipitation probability max'],.72)
        self.assertAlmostEqual(response['percent precipitation probability min'],.18)
        self.assertNotIn('99',text)
        self.assertNotIn('92',text)

    def test_utility(self):
        x=torch.zeros(4,requires_grad=True)
        loss=utility(x,x.detach(),torch.tensor([0.,1.]))
        loss.backward()
        self.assertEqual(float(x.grad[0]),0.)
        self.assertLess(float(x.grad[2]),0.)
        self.assertGreater(float(x.grad[3]),0.)

    def test_likelihood(self):
        q=np.random.default_rng(SEED)
        a=q.normal(size=24);v=q.normal(size=24)
        args=csr_matrix(q.normal(size=(31,8))),q.normal(size=(31,3)),q.integers(3,size=31),q.random(31),REG
        _,g=objective(a,*args)
        approx=(objective(a+v*1.e-5,*args)[0]-objective(a-v*1.e-5,*args)[0])*5.e4
        np.testing.assert_allclose(approx,g@v,rtol=1.e-7)

    def test_sparse(self):
        q=np.random.default_rng(SEED)
        u=q.normal(size=(300,5));u[:,0]=1.
        x=csr_matrix(q.normal(size=(300,15)))
        w=q.uniform(size=300);res=q.normal(size=(300,3))
        out=solve(u,x,u[:80],x[:80],w,res,10.)
        gain=np.linalg.solve((u.T*w)@u+np.diag([0]+[RIDGE]*4),u.T*w)
        a=x.toarray()-u@(gain@x)
        coef=np.linalg.solve((a.T*w)@a+10*np.eye(a.shape[1]),(a.T*w)@(res-u@(gain@res)))
        np.testing.assert_allclose(out,a[:80]@coef,atol=1e-5)


if __name__=='__main__':unittest.main()
