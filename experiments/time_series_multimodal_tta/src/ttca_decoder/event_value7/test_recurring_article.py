import itertools
import unittest
import numpy as np
from value_recurask import resolve,terms,wording
from value_recurread import join,fill
from value_recurtrial import copy_mask,method,OMIT,BOTH
from value_issuemissing import measurement


class RecurringQuery(unittest.TestCase):
    def test_dates_do_not_union_two_articles(self):
        labels=[{'cloud'},{'wind'},{'cloud'},{'wind'}]
        self.assertEqual(resolve('cloud wind',labels,[1,1,2,2],2),('cloud',2,0))

    def test_no_duplicate_dates_and_no_invention(self):
        labels=[{'cloud','wind'},{'cloud','wind','hail'},{'cloud'},{'wind'}]
        self.assertEqual(resolve('cloud wind',labels,[1,1,2,3],2),('cloud',2,1))
        self.assertEqual(resolve('storm',labels,[1,1,2,3],1),('',0,0))
        self.assertEqual(resolve('STOP',labels,[1,1,2,3],1),('',0,0))

    def test_matches_brute_force(self):
        rng=np.random.default_rng(2022)
        q='wind cloud thunder heat frost fog'
        vocab=sorted(terms(q))
        for trial in range(40):
            heads=[{w for w in vocab if rng.random()<0.55}for j in range(40)]
            ds=rng.integers(1,15,len(heads))
            def n(x):
                return len({int(d)for h,d in zip(heads,ds)if set(x)<=h})
            m=1+trial%18
            valid=[(-k,-n(x),' '.join(x))for k in range(1,len(vocab)+1)
                 for x in itertools.combinations(vocab,k)if n(x)>=m]
            _,days,answer=min(valid,default=(0,0,''))
            self.assertEqual(resolve(q,heads,ds,m),(answer,-days,n(vocab)))

    def test_terms_cancel_once(self):
        x,y,z=wording('cloud cloud wind','rain cloud')
        self.assertEqual(dict(zip(x,y)),{'wind':1,'rain':-1})
        self.assertEqual(z,['cloud'])
        self.assertEqual(wording('STOP','STOP'),([],[],[]))

    def test_absent_difference(self):
        d=dict(signal=np.array([np.nan,np.nan,0.,1.]),count=np.array([0,0,2,1]),
            receipt=np.array([-1,9,4,10]),volume=np.array([0,5,1,1]))
        np.testing.assert_equal(measurement(d),[np.nan,0.,0.,1.])
        self.assertTrue(np.isnan(d['signal'][1]))
        self.assertEqual(method(OMIT),BOTH)

    def test_past_only_where_billed(self):
        take=np.array([[1,1,0,1],[0,1,1,0]],bool)
        existed=np.array([[0,1,1],[1,0,1]],bool)
        np.testing.assert_equal(copy_mask(take,dict(taken=existed),3),[[0,1,0,0],[0,0,1,0]])
        self.assertFalse(copy_mask(take,None,3).any())

    def test_ledger_columns(self):
        def pack(x):
            v=np.array(x)
            return dict(scale=v.T,active=v,cal=np.array([1,2]))
        g=pack([[1,4],[2,5]])
        ext=pack([[3],[6]])
        r=join(g,ext)
        np.testing.assert_equal(r['active'],[[1,4,3],[2,5,6]])
        np.testing.assert_equal(r['scale'],r['active'].T)
        fill(g,ext,np.array([False,True]))
        np.testing.assert_equal(g['active'],[[1,3],[2,6]])
        np.testing.assert_equal(g['scale'],g['active'].T)
        with self.assertRaises(AssertionError):join(g,ext|{'cal':np.array([7,8])})


if __name__=='__main__':
    unittest.main()
