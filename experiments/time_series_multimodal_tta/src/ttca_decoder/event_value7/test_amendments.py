"""Synthetic controls for amendments. No historical outcomes needed."""
import unittest
import numpy as np
from value_amend import decode,ASK,evidence,STAT,PLACEBO,BLIND,REAL
from value_amendindex import structure,MODES,DESK,PLAIN
from value_amendbid import incremental,edited_index,ENOUGH
from value_lexorigin import separate,credit
from value_family import pairs


class Amendments(unittest.TestCase):
    def test_one_edit_including_decline(self):
        self.assertEqual(decode('wind',['storm']),(ASK,['wind']))
        self.assertEqual(decode('STOP',['storm']),('stop',[]))
        self.assertEqual(decode('storms',['storm']),('repeated',[]))
        self.assertEqual(decode('bad choice',['storm']),('invalid',[]))
        self.assertNotEqual(decode('2031',['storm'])[0],ASK)

    def test_prior_removed_and_outcome_rotation(self):
        y=np.r_[np.zeros(12,int),np.ones(12,int)]
        p=np.full((24,2),.5)
        x=np.column_stack((y,1.-y,np.ones(len(y))))
        base=np.ones(24)
        a=evidence(x,p,y,base)
        b=evidence(x,p,y,base,True)
        np.testing.assert_allclose(a,-b,atol=1.e-8)
        self.assertGreater(a[0,1],0)
        self.assertLess(a[0,0],0)

    def test_cache_not_duplicated_and_invalid_means_old(self):
        legacy=[dict(channel=DESK,index=i,words=r,side=PLAIN)
                    for i,r in enumerate([['wind'],['rain','wind']])]
        add={k:dict(status=ASK,terms=['wind','winter'])for k in MODES}
        add[STAT]=dict(status=ASK,terms=['rain','wind'])
        add[PLACEBO]=dict(status='stop',terms=['wind'])
        keys,idx,_=structure(legacy,{'0':add})
        self.assertEqual(len(keys),3)
        self.assertEqual(idx[STAT],[1,1])
        self.assertEqual(idx[PLACEBO],[0,1])
        self.assertEqual(idx[REAL],idx[BLIND])
        np.testing.assert_array_equal(edited_index(np.array([-1,0,1]),np.asarray(idx[REAL])),[-1,2,1])

    def test_cannot_profit_from_harm_or_loss(self):
        n=ENOUGH
        memo=dict(active=np.ones((n,3),bool),brier=np.tile([0.,2.,3.],(n,1)),
                  net=np.tile([0.,0.,-1.],(n,1)))
        meta=dict(w=np.ones((6,n)))
        def test():
            return incremental(dict(memo=memo),meta,np.array([0,0,0,1,1,-1]),np.array([0,1,2,0,2,-1]))
        np.testing.assert_array_equal(test(),[False,True,False,False,False,False])
        memo['active'][0,1]=False
        self.assertFalse(test().any())

    def test_unequal_local_reward_blocks_change(self):
        x=np.ones((ENOUGH,2));x[:,0]=0.;x[0,1]=-1.
        h=dict(memo=dict(active=np.ones_like(x,bool),net=np.zeros_like(x),brier=x))
        w=np.ones((2,ENOUGH));w[0,0]=ENOUGH+1
        ok=incremental(h,dict(w=w),np.array([0,0]),np.array([1,1]))
        np.testing.assert_array_equal(ok,[False,True])

    def test_partition_and_exact_credit(self):
        x=np.array([[0.,1.,1.]])
        y=np.array([[1.,0.,0.]])
        out=separate(x,y,np.array([True,False,False]))
        np.testing.assert_array_equal(out[2],[[0,0,0]])
        np.testing.assert_array_equal(out[3],[[1,1,1]])
        np.testing.assert_allclose(credit(out.mean(-1).T),[[2./3,-1./3,1./3]])

    def test_no_inverse_duplicates_in_sensitivity(self):
        self.assertEqual(pairs(['base,a,b','a,c']),[('base','a'),('base','b'),('a','c')])
        with self.assertRaises(AssertionError):pairs(['a,b','b,a'])


if __name__=='__main__':
    unittest.main()
