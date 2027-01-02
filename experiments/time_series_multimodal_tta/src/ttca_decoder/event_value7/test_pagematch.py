"""Regression for receipt-preserving separation and conservative quote clocks."""
from unittest import TestCase
import numpy as np
import value_pagematch as m
import value_pagetrade as p
import value_pagetrialseq as r
import value_quotecache as q
import value_quoteminute as v


class ArticleTests(TestCase):
    def setUp(self):
        self.lookup=m.index([('earnings','beat','exceeded'),('japan','earnings'),()])
        self.row=dict(heading='earnings',desc='notice',text='Japan',
            verified=False,items=[dict(heading='growth',text='beat',first=True)])

    def test_crossing(self):
        self.assertEqual(m.links('earnings beat from Japan',self.lookup)[0],{0,1})
        for a in m.coverage(self.row,self.lookup).values():self.assertFalse(a)

    def test_room(self):
        s='earnings '+'more '*12+'beat'
        self.assertEqual(m.links(s,self.lookup,True),({0},set()))
        self.assertEqual(m.links('earnings. Beat',self.lookup,True),({0},set()))
        self.assertEqual(m.links('earnings beat',self.lookup,True),({0},{0}))

    def test_one_time(self):
        j=self.row['items'][0]
        j.update(heading='earnings',first=False)
        a=m.coverage(self.row,self.lookup)
        self.assertTrue(a[m.BOUNDARY])
        self.assertFalse(a[m.BOTH])
        j.update(first=True)
        self.assertEqual(m.coverage(self.row,self.lookup)[m.BOTH],{0})

    def test_only_one_channel(self):
        a=np.array([[[8,3]]]);d={'by':['other',p.SUBJECT],p.JOINT:a}
        y=p.repair(d,p.FIXED,{p.JOINT:{'original':a[:,:,1],p.FIXED:np.array([[2]])}})
        self.assertEqual(y[p.JOINT].tolist(),[[[8,2]]])
        self.assertEqual(d[p.JOINT].tolist(),[[[8,3]]])
        self.assertIs(p.repair(d,p.FIXED,{}),d)

    def test_reused(self):
        self.assertIn(r.MAIN_TREATMENT,r.primary()[0].split(','))
        self.assertTrue(r.BASE_PLAN.startswith(p.PREFIX))
        self.assertTrue(any(r.MATCH in a for a in r.primary()))
        self.assertNotEqual(p.root(p.INDEPENDENT)[0],p.root(p.FIXED)[0])


class QuoteTests(TestCase):
    def test_calendar(self):
        a,b=q.bounds('202002')
        self.assertEqual(b-a,29*q.DAY)
        self.assertEqual(b,q.bounds('202003')[0])
        self.assertTrue(q.where('JP225m','201909').endswith('/JP225m/2019/09/Exness_JP225m_2019_09.zip'))

    def test_clock(self):
        a,d=v.aggregate(np.array([0,50000,20000,60000,120000,3000,54000]),
            np.array([10.,14,19,12,6,2,0]),np.array([12.,16,21,14,8,1,1]),0,120)
        self.assertEqual((d['bad'],d['outside'],d['inversions']),(2,1,1))
        self.assertEqual(a['end'].tolist(),[60,120])
        self.assertEqual(a['last'].tolist(),[15,13])
        self.assertEqual(a['high'][0],20)
        y,t=v.take(a,[360,361,420,421,6001])
        self.assertEqual(y.tolist(),[0,15,15,13,0])
        self.assertEqual(t.tolist(),[0,50000,50000,60000,0])

    def test_empty(self):
        a,d=v.aggregate(np.array([40000]),np.array([0]),np.array([1]),0,60)
        self.assertEqual(d['bad'],1)
        np.testing.assert_array_equal(v.take(a,[360,361])[0],0)

    def test_equal(self):
        a,_=v.aggregate(np.array([40500,40500]),np.array([1.,2.]),np.array([3.,4.]),0,60)
        self.assertEqual(a['first'][0],2)
        self.assertEqual(a['last'][0],3)
        self.assertEqual(a['count'][0],2)
