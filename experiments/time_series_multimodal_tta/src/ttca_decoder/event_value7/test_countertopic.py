"""Keep coverage constraints, task visibility and lexical interventions distinct."""
import unittest
import numpy as np
import value_measurelines as m
import value_countertopic as q
import value_counterterms as w


class Observations(unittest.TestCase):
    def test_support(self):
        a=np.array([0,100,200])
        b=np.array([0,0,199])
        support=a==0
        self.assertTrue(m.valid_time(b,np.array([0,0,13]),a,support))
        self.assertFalse(m.valid_time(b,np.array([1,0,13]),a,support))
        self.assertFalse(m.valid_time(b+1,np.array([1,1,1]),a,support))
        self.assertFalse(m.valid_time(b,np.array([0,0,13]),a,~support))
        self.assertFalse(m.valid_time(a,np.array([0,1,1]),a,support))

    def test_empty_station(self):
        x=np.array([[1.,2],[np.nan,5],[5,0]])
        row=np.array([1,1,3])
        ix=m.nearest(4,row,np.array([1,0,9]))
        np.testing.assert_array_equal(ix,[-1,1,-1,2])
        np.testing.assert_equal(m.means(x,row,4),[[np.nan]*2,[1,3.5],[np.nan]*2,[5.,0.]])
        self.assertTrue(np.isnan(x[ix[1],0]))

    def test_delay(self):
        a=dict(kind=m.GROUP,word='last_gap',meaning=m.INTRO['last']+' deviation')
        b=a|dict(meaning='visible hour ending 80 minutes before close deviation')
        self.assertTrue(m.compatible([a],[b]))
        self.assertFalse(m.compatible([a],[a]))
        self.assertFalse(m.compatible([a],[b|dict(word='first_gap')]))
        self.assertFalse(m.compatible([a],[b|dict(kind=m.PAPER)]))

    def test_calendar(self):
        i,j=m.align(np.array([0,4,5,5,8,10]),np.array([3,4,5,10,11]))
        np.testing.assert_array_equal(i,[1,2,3,5])
        np.testing.assert_array_equal(j,[1,2,2,3])

    def test_terms(self):
        self.assertEqual(len(m.forecasts()),32)
        self.assertEqual(len(m.reports()),22)
        self.assertEqual(m.forecasts()[-1][0],'last_maximum_frozen')


class Planner(unittest.TestCase):
    def test_reversal(self):
        h=dict(entries=[dict(kind=q.GROUP,word='w'+str(i))for i in range(4)],
               n=np.full((4,2),q.MIN),scores=np.arange(16).reshape(4,2,2))
        for arm in (q.TRUE,q.ABSENT,q.SHIFT,q.PLAIN):
            r=q.describe(h,q.GROUP,0,1,'name',arm)
            if arm==q.PLAIN:self.assertEqual(r,[])
            elif arm==q.ABSENT:self.assertEqual(r,['w0','w1','w2','w3'])
            else:self.assertEqual(r[0],'w0 +1.00/+1.00')
        self.assertEqual(q.describe(h,q.GROUP,1,0,'name',q.TRUE)[0],'w0 -1.00/-1.00')

    def test_generated(self):
        f=['near_first_pop','region_first_pop']
        s,k,v=w.parse('+near_first_pop -region_first_pop',m.POINT,f)
        self.assertEqual((s,k,v),('valid',f,[1,-1]))
        for text in ('+near_first_pop -region_z','+near_first_pop','+near_first_pop -near_first_pop',
              '+near_first_pop -region_first_pop +even','STOP','rain'):
            self.assertNotEqual(w.parse(text,m.POINT,f)[0],'valid')
        self.assertEqual(w.parse('+storms +lightning',m.PAPER,[])[0],'valid')


if __name__=='__main__':unittest.main()
