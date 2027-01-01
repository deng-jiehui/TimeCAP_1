import unittest
from unittest.mock import patch
from value_knownpart import (np,SEED,propose,RAW,NEW,FIT,AT_TIME,KNOWN,PREDICTED,
    REBUILT,MAXIMUM,COST_FREE,MODELS,limit)
from value_knowncheck import replay


class TestKnownPart(unittest.TestCase):
    @staticmethod
    def make():
        rng=np.random.default_rng(SEED)
        a=rng.normal(size=(88,6))
        p=rng.dirichlet(np.ones(3),88)
        x=a[:,:4]+rng.normal(size=(88,4))*.1
        y=rng.integers(0,3,80)
        x[::5,1]=np.nan
        return p[:80],y,x[:80],a[:80],p[80:],x[80:],a[80:]

    def test_zero_future(self):
        p,y,x,a,u,v,b=self.make()
        first,_,terms=propose(p,y,x,a,u,v,b,True)
        changed=v.copy();changed[1:]=changed[1:]*10
        future=b.copy();future[1:]*=10
        changed_,_,other=propose(p,y,x,a,u,changed,future,True)
        for k in MODELS:np.testing.assert_array_equal(first[k][0],changed_[k][0])
        for k in terms:np.testing.assert_array_equal(terms[k][0],other[k][0])

    def test_no_current_documents(self):
        p,y,x,a,u,v,b=self.make()
        first,_,_=propose(p,y,x,a,u,v,b)
        blank,observed,_=propose(p,y,x,a,u,np.full_like(v,np.nan),b)
        self.assertFalse(observed.any())
        for k in COST_FREE:
            self.assertTrue(np.any(first[k]))
            np.testing.assert_array_equal(first[k],blank[k])
        for k in set(MODELS)-set(COST_FREE):self.assertFalse(np.any(blank[k]))

    def test_measured_reconstruction(self):
        p,y,x,a,u,v,b=self.make()
        d,active,w=propose(p,y,x,a,u,v,b,True)
        self.assertFalse(active[0,1])
        self.assertTrue(np.any(d[NEW]))
        for k,a_ in d.items():
            self.assertLessEqual(float(np.max(abs(a_))),MAXIMUM+1.e-12)
            if k not in COST_FREE:self.assertFalse(np.any(a_[~active]))
        np.testing.assert_allclose((w['expected']+w['unexpected'])[active],w['signal'][active],atol=1.e-12)

    def test_no_fixed_information(self):
        p,y,x,a,u,v,b=self.make()
        f,_,_=propose(p,y,x,a*0,u,v,b*0,True)
        for k in (KNOWN,AT_TIME,PREDICTED):self.assertFalse(np.any(f[k]))
        for k in (NEW,FIT,REBUILT):np.testing.assert_allclose(f[k],f[RAW])

    def test_no_search_columns(self):
        p,y,x,a,u,v,b=self.make()
        f,review,_=propose(p,y,x[:,:0],a,u,v[:,:0],b)
        self.assertEqual(review.shape,(8,0))
        for x in f.values():self.assertEqual(x.shape,(8,0,3))

    @patch('value_knowncheck.post_value',return_value=np.array([1.,1.]))
    def test_virtual_not_an_external_request(self,_):
        p=np.array([[[.5,.5],[.5,.5]]])
        z=dict(p=p,pred=p.argmax(-1),off=0.*p,slope=np.ones_like(p))
        idx=np.array([0,-1]);hit=np.zeros(2,bool)
        shift=np.array([[[0.,.1]],[[0.,.1]]])
        u=dict(keys=['one'],weight=np.zeros((2,2)))
        a=replay(z,idx,hit,shift,{},u,KNOWN)
        self.assertFalse(a['asked'].any()or a['observed'].any())
        self.assertTrue((a['request']==-1).all())
        np.testing.assert_array_equal(a['pred'],[[1,0]])
        np.testing.assert_array_equal(replay(z,idx,hit,shift,{},u,RAW)['p'],p)
