import unittest
import numpy as np
from value_sequences import parse,projected,document,verify
from value_tracks import summarize
from value_response import identity,correction
from value_valid import protect
from value_nooffer import choice,act
from value_contracts import key,space,contribution,reward
from value_repeatable import periods
from test_commitment import fixture


class DatedEvidence(unittest.TestCase):
    def test_occurrence(self):
        z={k:np.zeros(3)for k in ('PPO','TMP','DPT','WSP','POZ','POS','CIG','VIS')}
        z.update(TYP=np.array([1.,0.,1.]),PCO=np.array([0.,1.,np.nan]))
        d=projected(z)
        np.testing.assert_array_equal(d['rain type with precip yes'],[0.,0.,np.nan])
        np.testing.assert_array_equal(d['rain type conditional on precipitation'],[1.,0.,1.])

    def test_publication(self):
        d=document('example','office','new',19,'notice',{'a':[1.,np.nan,3.]},[(19,'public')],validity=[40,50])
        np.testing.assert_array_equal(parse(d['body'])['a'],[1.,np.nan,3.])
        r=dict(cut=20,start=40,end=50)
        self.assertTrue(verify(r,d))
        for wrong in [dict(r,cut=19),dict(r,start=39),dict(r,end=51)]:
            with self.assertRaises(AssertionError):verify(wrong,d)
        with self.assertRaises(AssertionError):
            document('example','office','new',19,'notice',{'a':[1.,2.]},[(21,'public')])
        with self.assertRaises(AssertionError):verify(r,dict(d,body='replacement'))

    def test_scale(self):
        x=np.array([[0.]*6+[1.]*6,[0.]*3+[np.nan]*9])
        d=summarize(x)
        np.testing.assert_array_equal(d['first quarter'],[0.,0.])
        np.testing.assert_array_equal(d['last quarter'],[1.,np.nan])
        np.testing.assert_array_equal(d['change'],[1.,np.nan])
        np.testing.assert_array_equal(d['high'],[1.,np.nan])

    def test_key(self):
        d=dict(mode='informed',arm='a',topic=['agency','title',0.])
        self.assertEqual(key(d),key(dict(d,arm='b')))
        self.assertNotEqual(key(d),key(dict(d,topic=['agency','title',1.])))
        self.assertNotEqual(key(d),key(dict(d,topic=['agency','another',0.])))

    def test_numerical_dust(self):
        r=dict(support=1.e-7,field='amount',slope=.2,key='amount / level')
        self.assertEqual(protect([r],'direct')[0]['slope'],0.)
        strong=dict(r,support=2.)
        self.assertEqual(protect([strong],'direct')[0],strong)
        self.assertEqual(protect([dict(strong,field='release age days')],'direct'),[])

    def test_no_topic(self):
        z=fixture(10)
        ctx=dict(z=z,defs=[dict(mode='target')],version='one',ok=np.ones((10,1),bool),
           signal=np.ones((10,1,2)),a=dict(status=np.full((10,1),'search'),doc=np.full((10,1),'x')),
           history={})
        col,tried=choice(ctx,'new')
        self.assertTrue((col==-1).all())
        self.assertFalse(tried.any())
        given=act(ctx,col,tried|True)
        np.testing.assert_array_equal(given['p'],z['p'])
        self.assertFalse(given['asked'].any())
        self.assertFalse((given['request']>=0).any())

    def test_score(self):
        z=fixture(40)
        delta=np.zeros((40,2,2))
        delta[:,1,0]=1.
        r=reward(z,z['y'],delta,'joint')
        np.testing.assert_array_equal(r[:,0],0.)
        np.testing.assert_array_equal(r[:,:,0],0.)
        masks=periods(z['times'],z['end'],True)
        scores=contribution(np.ones((2,40)),r,masks)
        np.testing.assert_array_equal(scores[:,:,0],0.)


if __name__=='__main__':unittest.main()
