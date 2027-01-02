import unittest
import numpy as np
import value_crosscredit as a
import value_crossreader as b
import value_crossproposal as p
import value_crossconfirm as c
import value_crosssearch as s


class Outcomes(unittest.TestCase):
    def test_skew(self):
        x=np.arange(48)%2
        prob=np.tile([[.5,.5]],(48,1))
        z=np.column_stack([x,x*0]).astype(float)[:,None,:]
        z[:6,0,0]=np.nan
        n,ok,corr=a.association(prob,x,z)
        np.testing.assert_equal(ok,[[True,False]])
        self.assertEqual(n[0,0],42)
        self.assertGreater(corr[0,0,0,1],.999)
        np.testing.assert_equal(corr[:,:,1,0],-corr[:,:,0,1])

    def test_missing_in_denominator(self):
        score=np.array([.9,.1,.9,.1])[:,None,None,None]
        known=np.array([True,True,False,False])[:,None]
        y=np.array([1,0,0,1])[:,None,None]
        size,v,_=a.skill(known,score,np.ones_like(score)*.5,y)
        self.assertEqual(int(size[0,0,0]),2)
        self.assertAlmostEqual(float(v[0,0,0]),.12)

    def test_keep(self):
        x=np.arange(48)%2
        p=np.full((48,2),.5);q=np.full((3,2),.5)
        prior={'forecast':(.2+.6*x[:,None]),'base':p[:,:1]}
        live={'forecast':np.array([[.8],[.2],[np.nan]]),'base':q[:,:1]}
        fact=b.foundation(p,x,x[:,None].astype(float))
        t,active,coeff=b.update(p,q,fact,[0],prior,live)
        self.assertTrue(t[0,0,1]>0. and t[1,0,1]<0.)
        self.assertLessEqual(np.max(np.abs(t)),b.MAXIMUM)
        np.testing.assert_equal(t[2,0],0)
        np.testing.assert_equal(active[:,0],[1,1,0])
        for v in (b.FALLBACK,):
            u,r,h=b.update(p,q,fact,[0],prior,live,v)
            self.assertFalse(u.any()or r.any()or h.any())
        opposite={'forecast':1.-prior['forecast'],'base':prior['base']}
        u,r,h=b.update(p,q,fact,[0],opposite,live)
        self.assertFalse(u.any()or r.any()or h.any())

    def test_shift(self):
        x=np.arange(16).reshape(4,4).astype(float)
        x[0,1]=np.nan
        y=b.slide(x,np.isfinite(x))
        self.assertTrue(np.isnan(y[0,1]))
        np.testing.assert_equal(np.sort(y,axis=0),np.sort(x,axis=0))


class Search(unittest.TestCase):
    def test_code(self):
        key=['ABC','OBS_ABC','ABCD']
        self.assertEqual(p.code('ABC xyz',key),0)
        self.assertEqual(p.code('obs_abc xyz',key),1)
        self.assertEqual(p.code('AB xyz',key),-1)
        self.assertEqual(p.code('ABC and abcd',key),-2)

    def test_replacement(self):
        x=np.array([[1,0],[1,1]],bool)
        f=lambda v:c.parse(v,['ABC','DEF'],x)
        self.assertEqual(f('ABC E1')[-1],'unavailable')
        self.assertEqual(f('DEF E1'),(1,1,'ok'))
        self.assertEqual(f('DEF ABC E0')[-1],'invalid')
        self.assertEqual(f('stop')[-1],'stop')

    def test_letters(self):
        self.assertEqual(s.parse('B',[2,8,3]),('ok',8))
        self.assertEqual(s.parse('C',[7,8]),('invalid',-1))
        self.assertEqual(s.parse('STOP',[7,8]),('stop',-1))
        self.assertEqual(s.parse('A',[]),('na',-1))

    def test_hide(self):
        mask=np.array([1,1,0],bool)
        x=np.array([2.,-7.,0.])
        np.testing.assert_equal(p.display(x,mask,p.MOVED),['-7.0','+2.0','-'])
        np.testing.assert_equal(p.display(x,mask,p.HIDDEN),['?','?','-'])
        np.testing.assert_equal(p.display(x,mask,p.PAID),['+2.0','-7.0','-'])

    def test_only_authorized(self):
        d=dict(keys=['AB','CD','EF'],label=['p','q','r'])
        q='AB indicator policy'
        vec={s.signature(s.evidence(k)):np.array([x])for k,x in zip(d['label'],[.1,.2,.9])}
        vec[s.signature(s.query(q,0))]=np.ones(1)
        self.assertEqual(s.rank(d,q,vec,[True,True,True]),(0,[0,2,1]))
        self.assertEqual(s.rank(d,q,vec,[False,True,True]),(0,[2,1]))
        self.assertEqual(s.rank(d,q,vec,[False]*3),(0,[]))


if __name__=='__main__':unittest.main()
