"""Exercise purchase, delivery, masking and budget invariants with no run outputs."""
import unittest
from unittest.mock import patch
from value_clippingtrial import (np,TOP,ALWAYS,REDACT,TASKS,SEED,SAME,BROAD,
    DEFAULT,SAME_STAT,SAME_SEM,SAME_TOP,FORCE,FULL,OPEN,MARGINAL,
    ARMS,BASES,primary,further,pairs,MEAN,CONTROLS,
    GROUPS,WRITERS,SEMANTIC,STATISTICAL)
from value_clippingtrade import appoint,EQUAL
from value_clippingreceipt import decode,read_counts,materialize
import value_clippingreceipt as view
from scipy.sparse import csr_matrix


class FrozenQueries(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(ARMS),len(set(ARMS)))
        self.assertFalse(set(ARMS)&set(BASES))
        fields=set(u for pair in pairs(primary())for u in pair)
        for group in GROUPS.values():self.assertTrue(set(group)<=fields)
        self.assertTrue(fields<=set(ARMS)|set(BASES))
        for a,b in pairs(further()):self.assertTrue({a,b}<=set(ARMS)|set(BASES))

    def test_placebo(self):
        x=np.empty((3,0))
        out=appoint(np.ones(3),np.zeros(3),[],[],x,x)
        self.assertEqual(set(out),set(OPEN))
        self.assertTrue(all(np.all(v[0]<0)for v in out.values()))

    def test_receipt(self):
        idx={k:0 for k in WRITERS+CONTROLS+EQUAL}
        idx.update({SAME_STAT:1,SAME_SEM:2,SEMANTIC:2,STATISTICAL:1})
        book=[dict(indices=idx,b=1,a=0)]
        q=np.array([[1.,2.,3.],[0.,0.,.1],[.2,0.,0.],[1.,1.,1.]])
        second=np.ones_like(q);second[:3,1]=2.
        d=appoint(np.array([1,1,1,0]),np.array([0,0,0,1]),book,[['a'],['b'],['c']],q,second)
        self.assertEqual(d[FULL][0].tolist(),[0,-1,0,-1])
        self.assertEqual(d[FORCE][0].tolist(),[0,0,0,-1])
        self.assertEqual(d[SAME][0].tolist(),[2,-1,1,-1])
        self.assertEqual(d[DEFAULT][0].tolist(),[2,-1,-1,-1])
        self.assertEqual(d[BROAD][0].tolist(),[2,2,-1,-1])

    def test_charged_only(self):
        d=dict(col={'panic':0,'recovery':1},body=csr_matrix(np.array([[3,4],[5,8],[6,2]])))
        x=dict(kind='posts',visible=np.ones(3,bool),rows=np.arange(3),at=np.arange(3)+5,
               size=np.full(3,25),documents=np.ones(3,int))
        b=np.array([[1,0],[0,1],[0,0]],bool)
        with patch.object(view,'shelf',return_value=d):
            got=read_counts([x],[['panic'],['recovery','unused']],b)
        np.testing.assert_equal(got['raw'][:,:,0],[[3,0],[0,8],[0,0]])
        self.assertEqual(got['volume'][-1,0],0)
        mask=materialize(got,b,np.array([False]))
        self.assertTrue(np.isnan(mask['reading']).all())
        self.assertFalse(mask['raw'].any())
        head=materialize(got,b,np.array([True]))
        self.assertFalse(np.isfinite(head['reading'][~b]).any())

    def test_vector_order_check(self):
        v=view.ordered_values(np.array([-1,-1]),dict(x=np.empty((2,0,3))),'x')
        np.testing.assert_equal(v,np.zeros((2,3)))
        v=view.ordered_values(np.array([0,-1]),dict(x=np.array([[[3,2]],[[2,4]]])),'x')
        np.testing.assert_equal(v,[[3,2],[0,0]])

    def test_exact_reset(self):
        n=4
        p=np.ones((3,n,2))*.5
        z=dict(p=p,pred=np.zeros((3,n),int),slope=np.ones_like(p),off=np.zeros_like(p))
        a=np.array([[1.,1.]])
        q=np.array([0,0,-1,0])
        r=dict(seen=np.array([[1],[0],[0],[1]],bool),
            ready=np.array([[1],[0],[0],[1]],bool),x=np.array([[[-.12,.12]],[[0.,0.]],[[0.,0.]],[[.1,-.1]]]))
        r.update({k:np.ones((n,1),int)for k in ('bill','words','extent','blocks','station','report',
            'posts','pages','latest')})
        r['known']=r['seen']*2
        x,rec,h=decode(z,q,a,r,q,FULL)
        self.assertEqual((rec['paid'],rec['modified'],rec['failed']),(3,2,1))
        np.testing.assert_equal(x['p'][:,1:3],p[:,1:3])
        y,c,g=decode(z,q,a,r,q,REDACT)
        self.assertEqual(c['modified'],0)
        np.testing.assert_equal(h['q'],g['q'])
        np.testing.assert_equal(y['p'],p)
        np.testing.assert_equal(y['pred'],z['pred'])


if __name__=='__main__':unittest.main()
