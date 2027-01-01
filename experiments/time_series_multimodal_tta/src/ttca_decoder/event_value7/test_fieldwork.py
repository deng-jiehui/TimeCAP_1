"""Receipt, coverage, cost and release boundary checks, using only small fabricated records."""
import unittest
import value_cardsheet as j
import value_fieldwork as f
import value_outlookmap as g
import value_cfe as c
from datetime import date
import numpy as np


class Publications(unittest.TestCase):
    def test_delayed(self):
        def doc(when,a,b,day=1):return dict(start=a,end=b,issued=when-1,available=when,day=day)
        rows=[doc(1,1,12),doc(2,0,10),doc(3,5,20),doc(4,12,13,2),
              doc(5,0,10),doc(6,25,26),doc(7,5,20),doc(10,11,20,2)]
        self.assertEqual(g.active(rows,10,10,20),{1:rows[6],2:rows[3]})
        self.assertEqual(g.active(rows[:-1],10,10,20),g.active(rows,10,10,20))
        self.assertEqual(g.active(rows,2,10,20),{1:rows[0]})
        self.assertEqual(g.active(rows,1,10,20),{})

    def test_map_summary(self):
        risk=np.array([1,2,3,0,0,1,2,1,0])
        self.assertEqual(g.describe(risk),dict(thunder=0,risk=0,area=6/9,exposure=10/9))
        risk[4]=2
        self.assertEqual(g.describe(risk)['thunder'],1)
        self.assertEqual(g.describe(risk)['exposure'],12/9)

    def test_timestamp(self):
        self.assertEqual(c.available(date(2021,3,12)),g.clock('202103131430'))
        self.assertEqual(c.available(date(2021,3,13)),g.clock('202103141330'))

    def test_curve(self):
        a=date(2021,1,19);b=date(2021,1,20)
        rows=[(a,date(2021,i,20),dict(Settle=i,Change=-.1,High=0.,Low=0.,
             **{'Total Volume':0,'Open Interest':22}),'monthly') for i in range(1,9)]
        self.assertIsNone(f.curve(rows[:6],c.available(a),b))
        self.assertIsNone(f.curve(rows[:4]+rows[5:],c.available(a),b))
        d=f.curve(rows[::-1],c.available(a),b)
        r=f.parse_issue(d)
        np.testing.assert_array_equal(r['settle'],np.arange(2,8))
        self.assertTrue(np.isnan(r['high']).all())
        self.assertTrue(np.all(r['volume']==0))
        self.assertEqual(len(d['source']['contracts']),6)
        d['body']+=' '
        with self.assertRaises(AssertionError):f.parse_issue(d)

    def test_same_hour_is_not_admissible(self):
        a=100*f.DAY
        doc=dict(when=a-1,time=a-2*f.H,fields={k:['90']*3+['0','10','999']+[' ']*21 for k in f.ROW.values()})
        for k,v in f.electrical(doc,a).items():
            np.testing.assert_array_equal(v[:4],[np.nan,0.,.10,np.nan])
        doc['when']=a
        with self.assertRaises(AssertionError):f.electrical(doc,a)
        self.assertEqual(set(j.AXIS),set(j.WORDS))


if __name__=='__main__':unittest.main()
