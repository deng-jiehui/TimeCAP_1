import unittest
from unittest.mock import patch
import numpy as np
import value_bid,value_consistency
from value_consistency import (part,periods,contract,strength,state,innovation,subject)
from value_bid import utility,evidence,apply,background
from value_tabcase import deindex
from test_commitment import fixture


class Stability(unittest.TestCase):
    def test_opposite(self):
        h=fixture(96)
        sides=periods(h['times'],h['end'],True)
        h['p']=h['p'].mean(0)
        obs=h['y']
        x=np.column_stack([obs,np.where(sides[0],obs,1-obs),np.ones_like(obs)])
        g=dict(i=h['ix'],x=x,group='fixed',keys=['a','b','c'],refs=list(h['ids']))
        scores,p=strength(h,g,sides)
        self.assertTrue((p[0,0]>0).all())
        np.testing.assert_array_equal(p[1,0],0.)
        np.testing.assert_allclose(p[2,0],0.,atol=1.e-6)
        r=contract(h,g,0,1,scores,p[0,0,1])
        self.assertGreater(r['slope'],0.)
        delta=innovation(r,h['x'],obs)
        self.assertTrue((delta[obs==0]<0).all()and(delta[obs==1]>0).all())
        self.assertLessEqual(abs(delta).max(),value_consistency.MAX_LOG)

    def test_price_and_missing(self):
        z=fixture(3)
        r=dict(group='published | X',key='printed',slope=1.,unit=.25,levels=[0,0,1,1],
               outcome=1,rate=1.,coef=[.625]+[0.]*(state(z).shape[1]-1))
        gain=utility(z,r,1.)
        self.assertTrue((gain>0.).all())
        np.testing.assert_array_equal(utility(z,r,0.),0.)
        g={'published | X':r}
        rows=dict(kind='published',issuer='X',fields={'printed':0.},time=-1)
        f={'ok':rows,'other':dict(rows,fields={'absent':0.})}
        refs=np.array([['ok'],['other'],['']])
        with patch.object(value_bid,'combined',return_value={'facts':f}):
            delta,ok=evidence(z,refs,g)
            np.testing.assert_array_equal(ok[:,0],[True,False,False])
            self.assertLess(delta[0,0,1],0.)
            np.testing.assert_array_equal(delta[1:],0.)
            a=dict(doc=refs,status=np.full(refs.shape,'search'))
            ctx=dict(a=a,z=z,signal=delta,ok=ok)
            requests=(np.zeros(len(refs),int),np.ones(len(refs),bool))
            item=apply(ctx,*requests)
            np.testing.assert_array_equal(item['p'][:,1:],z['p'][:,1:])
            np.testing.assert_array_equal(apply(ctx,*requests,'masked')['p'],z['p'])
            f['ok']['time']=z['times'][0]
            with self.assertRaises(AssertionError):evidence(z,refs,g)

    def test_no_lookahead(self):
        z=fixture(3,10);old=fixture(10,0)
        facts={'x':dict(kind='old',issuer='X',fields=dict(v=0.))}
        r={'old | X':dict(key='v')}
        d=[dict(arm='one')]
        with patch.object(value_bid,'combined',return_value={'facts':facts}):
            def price(x):
                return background(z,d,r,[(old,{},d,np.array(x)[:,None])],True)
            self.assertTrue((price(['x']*10)>0).all())
            np.testing.assert_array_equal(price(['']*8+['x','x']),0.)

    def test_prior(self):
        m=np.array([[[.3,.7],[.7,.3]]]*3)
        ind=np.array([[0,-1],[1,0]])
        v=deindex(m,ind,ind>=0)
        np.testing.assert_array_equal(v[0,1],[0.,0.])
        np.testing.assert_allclose(v[1,0],[.7,.3])
        with self.assertRaises(AssertionError):deindex(m,ind,ind>-2)


if __name__=='__main__':unittest.main()
