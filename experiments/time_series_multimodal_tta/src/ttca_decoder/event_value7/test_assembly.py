"""Regressions for tied clocks, ambiguous fields, matched costs and correlated updates."""
import unittest
import numpy as np
from value_routetime import asof
from value_witnesses import shared,estimate,project
from value_assembly import fit,clip,possible,offer,fee,authorize,choice,REG
from value_voices import split,eligible
from value_plenary import match_cost
from value_convene import stricter
from value_atlas import HARMONIC


def row(name,when='30 minutes',word='signed magnitude',cost=1):
    return dict(issuer=name,axis=when,word=word,topic=HARMONIC,cost=cost)


class TestAssembly(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(2026)

    def test_simultaneous(self):
        p=self.rng.dirichlet([1.,1.,1.],size=(3,30))
        q=self.rng.dirichlet([1.,1.,1.],size=(3,30))
        clocks=np.arange(30);clocks[14:16]=13
        r=asof(p,q,clocks)
        q[:,13:15]=1./3.;q[:,16:]=1./3.
        x=asof(p,q,clocks)
        np.testing.assert_array_equal(x[:,15],r[:,15])
        np.testing.assert_array_equal(x[:,:13],r[:,:13])

    def test_one_measurement(self):
        p=self.rng.dirichlet([2.,1.,2.],size=36)
        x=self.rng.normal(size=(36,1));y=self.rng.integers(3,size=36)
        b=fit(x,y,p);expected=estimate(x,y,p)[2]
        np.testing.assert_allclose(b,expected,atol=1.e-7)
        joint=fit(np.repeat(x,2,1),y,p)
        # Two copies cannot produce twice the update of a single informative report.
        self.assertLess(np.linalg.norm(joint.sum(0)),2.*np.linalg.norm(b))

    def test_joint(self):
        x=self.rng.normal(size=(60,3))
        p=self.rng.dirichlet([1.,1.,1.],size=60)
        y=self.rng.integers(3,size=60)
        coef=fit(x,y,p)
        g=REG*coef-x.T@(np.eye(3)[y]-p)
        r=x@coef
        g+=x.T@(p*(r-(r*p).sum(1,keepdims=True)))
        np.testing.assert_allclose(g,0.,atol=1.e-8)
        self.assertLessEqual(np.max(np.ptp(clip(x*5.),axis=1)),2.0000001)

    def test_opportunity(self):
        p=self.rng.dirichlet([1.,2.,3.],size=(3,46))
        z=dict(p=p,off=self.rng.normal(size=p.shape),slope=self.rng.random(p.shape))
        z['pred']=(z['off']+p*z['slope']).argmax(-1)
        examples=clip(self.rng.normal(size=(47,3)))
        mask=possible(z,examples)
        for d in examples:
            _,a=choice(z,np.tile(d,(46,1)))
            np.testing.assert_array_equal(a[:,~mask],z['pred'][:,~mask])
        self.assertFalse(possible(z,np.zeros_like(examples)).any())

    def test_no_lookup(self):
        h=dict(g=.2,older=.5,common=.1,f=.3,fix=1,harm=0,disp=.1,agree=.1,disagree=-.2)
        self.assertEqual(fee(h,'replica'),0.)
        h['older']=.1
        self.assertGreater(fee(h,'replica'),0.)
        x=np.array([[1.,-1.],[-1.,1.]])
        np.testing.assert_array_equal(authorize(h,x,'decision',0,1),[True,False])
        self.assertFalse(authorize(h,x,'keep',0,1).any())

    def test_residual(self):
        x=self.rng.random((84,4));x[60:,1]=np.nan
        c=np.ones((84,1));r,ok=project(x,c,c[:60],np.arange(60))
        self.assertFalse(ok[60:,1].any())
        self.assertFalse(r[60:,1].any())
        np.testing.assert_equal(shared(np.array([[1.,2.,-4.],[-1.,1.,-2.]])),[0.,1.,-2.])

    def test_phrase(self):
        self.assertEqual(split('Oil; gold; central bank')[0],'search')
        self.assertEqual(split('STOP')[0],'stop')
        for text in ('Aaa; Bbb; Ccc; Ddd','oil https://example.com','oil\nprice'):
            self.assertEqual(split(text)[0],'invalid')
        rows=[row('AUDJPY'),row('AUDJPY','10 minutes'),row('EURJPY')]
        np.testing.assert_equal(eligible('AUDJPY 10 min price',rows),[False,True,False])
        self.assertFalse(eligible('AUDJPY 120 min',rows).any())
        self.assertFalse(eligible('BCOUSD 10 min',rows).any())
        self.assertTrue(stricter('AUDJPY 10','AUDJPY 10 min signed magnitude',1,rows))
        self.assertFalse(stricter('AUDJPY','AUDJPY 10 min signed magnitude',1,rows))

    def test_equal_cost(self):
        rows=[row('A',cost=1),row('B',cost=2),row('C',cost=1),row('D',cost=2)]
        initial=(0,1)
        ids=match_cost(rows,initial,np.arange(len(rows)))
        self.assertEqual(set(ids),{2,3})
        self.assertEqual(sorted(rows[i]['cost']for i in initial),sorted(rows[i]['cost']for i in ids))
