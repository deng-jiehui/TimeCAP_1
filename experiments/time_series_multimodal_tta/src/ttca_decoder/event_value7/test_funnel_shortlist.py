"""Prices, missing returns and outcome-blind search contracts."""
from unittest import TestCase
from value_family import pairs
import value_funnelorders as a
import value_funnelmerge as b
from value_funnelaudit import columns
import numpy as np


class FunnelTest(TestCase):
    def setUp(self):
        self.h=dict(usable=np.ones((5,2,2),bool),mean=np.arange(20.).reshape((5,2,2)))
        self.d=dict(on=[1,0,0,1,0],kind=[a.LIVE,'station','station',a.LIVE,'statement'],
                    keys=['market','OBS_X3','f4','c','d'])
        self.row=dict(menu=dict(generated=[3,1],first=[2],words=[2,0,3]),arm=a.BOTH,offered=[0],
                        terms='OBS_X3 very wet and windy',who=1,event=0)

    def test_language(self):
        v=a.shortlist(self.h,self.d,self.row)
        self.assertEqual(v[a.RAW],[1])
        self.assertEqual(v[a.SINGLE],[3])
        self.assertEqual(v[a.ONLY],[1])
        self.assertEqual(v[a.UNLISTED],[0])
        self.assertEqual(v[a.FIRST],[2])
        self.assertEqual(v[a.TERMS],[2,0,3])
        self.assertEqual(v[a.TARGET],[4,3,2])
        self.assertEqual(v[a.PAIR],[4,3])
        self.assertEqual(v[a.FAVORITE],[3])

    def test_empty(self):
        for k in (a.BOTH,a.QUERY,a.NO_TOPIC):
            v=a.shortlist(self.h,self.d,self.row|dict(menu={},arm=k,who=-1,event=-1,offered=[]))
            self.assertFalse(any(map(len,v.values())))

    def test_train_not_spending(self):
        v=a.shortlist(self.h,self.d,self.row|dict(menu={},terms=''))
        self.assertEqual(v[a.BOTH],[])
        self.assertEqual(v[a.FREE],[4,3,2,1,0])
        self.assertEqual(v[a.PAIR],[])
        self.assertEqual(v[a.TARGET],[4,3,2])

    def test_identical_stat_source(self):
        self.h['usable'][4,1,0]=False
        p=a.shortlist(self.h,self.d,self.row)
        q=a.shortlist(self.h,self.d,self.row|dict(arm=a.EXTRA))
        self.assertEqual(p[a.TARGET],q[a.AUTO])
        self.assertEqual(p[a.FREE],q[a.STATS_FREE])
        self.assertNotIn(4,p[a.FREE])

    def test_stages(self):
        m=np.array([[0,1,0],[1,1,0],[0,1,1],[0,0,0]])
        for name,expected in [('confirmed',[1,1,0,0]),('written',[0]*4),('returned',[1,0,0,0])]:
            np.testing.assert_equal(columns(m,self.row|dict(phrase=''),name,self.h),expected)
        m=np.array([[0,1,0]])
        self.assertFalse(columns(m,self.row|dict(event=-1),'approved',self.h).any())

    def test_no_duplicates(self):
        for f in (a.primary,a.further,b.primary):self.assertTrue(pairs(f()))
        self.assertTrue(set(a.KEEP).isdisjoint(a.ARMS))
        self.assertIn(a.QUERY,a.SLOTS)
