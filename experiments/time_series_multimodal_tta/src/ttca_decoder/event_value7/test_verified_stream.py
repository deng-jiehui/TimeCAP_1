"""A partial tick, an incorrect clock or a later deleted row cannot be counted as a pre-cutoff observation."""
import unittest
from unittest.mock import patch
import sqlite3
import numpy as np
from value_streamtext import match,appearance,create
from value_snaptime import check_clock
from value_baskets import segment,ranked,expand,relative_path,CHANGE,PCTL


class Screens(unittest.TestCase):
    def test_end_before_forecast(self):
        a=np.array([599,660,719,778])
        whole=dict(stamp=a,released=a+600)
        np.testing.assert_equal(segment(whole,1320,600,720),[0,1,2])
        self.assertIsNone(segment(whole,1319,600,720))
        self.assertIsNone(segment(whole,1320,599,720))
        self.assertIsNone(segment(whole,1320,720,720))
        a[1]=640
        self.assertIsNone(segment(whole,1320,600,720))

    def test_clock_rejects_ambiguity(self):
        a=lambda r:dict(n=3100,rho=r)
        check_clock({k:{'0':a(.9),'3600':a(.05)}for k in ('0','1')})
        with self.assertRaises(AssertionError):
            check_clock({k:{'0':a(.9),'3600':a(.8)}for k in ('0','1')})

    def test_rank_is_signed(self):
        x=np.arange(1,21)
        self.assertAlmostEqual(ranked(-10,x),-.475)
        self.assertEqual(ranked(0,x),0.)
        prev=[dict(cut=i,at=i-1,receipt=str(i),values={CHANGE:float(i+1)})for i in range(20)]
        q=dict(cut=20,values={CHANGE:-10.})
        expand(q,prev)
        self.assertEqual(q['values'][PCTL],-.475)
        with self.assertRaises(AssertionError):expand(dict(cut=19,values={CHANGE:-10.}),prev)

    def test_breadth(self):
        x=np.array([[100.,10.],[102.,9.],[102.,11.]])
        v=relative_path(x)
        self.assertEqual(v['positive breadth'],1.)
        self.assertGreater(v['return dispersion'],0.)
        self.assertEqual(v['high minus close'],0.)


class Inverted(unittest.TestCase):
    def test_clean(self):
        a=(1,123456789,0,1,'@abc $SPY Fed hikes! http://untrusted.test')
        b=(5,123456789,0,-1,'$SPY FED Hikes...')
        self.assertEqual(appearance(a),appearance(b))
        self.assertEqual(appearance(a)[1],'fed hikes')

    @patch('value_streamtext.timeline',lambda:np.array([500]))
    def test_asof(self):
        db=sqlite3.connect(':memory:')
        try:
            db.execute("CREATE VIRTUAL TABLE terms USING fts5(x,content='',detail=none,columnsize=0,tokenize='ascii')")
            db.executemany('INSERT INTO terms(rowid,x) VALUES (?,?)',enumerate(('dip','week','dip','fed dip','dip','dip'),1))
            def lookup(q,op='OR',cap=5):
                return match(db,dict(at=np.array([20,40,60,60,80,100])),80,q,40,cap,op)
            np.testing.assert_equal(lookup('dip'),[3,2])
            np.testing.assert_equal(lookup('dip','OR',1),[3])
            np.testing.assert_equal(lookup('dip fed','AND'),[3])
            np.testing.assert_equal(lookup(None),[3,2,1])
            self.assertEqual(len(lookup('$SPY')),0)
        finally:db.close()


if __name__=='__main__':unittest.main()
