"""Frozen dispatch and refusal checks, no forecast archive or label file required."""
import unittest,sqlite3
from contextlib import closing
import numpy as np
import value_dispatches as ar
import value_literals as q
import value_literalpolicy as policy
import value_literalgain as account
import value_literalindex as ix
import value_filings as sec


class Reports(unittest.TestCase):
    def test_query(self):
        self.assertEqual(q.parse('STOP.'),('stop',()))
        self.assertEqual(q.parse('Dry, dry, Severe-thunderstorms'),
                         ('search',('dry','severe thunderstorms')))
        self.assertEqual(q.parse('a:b/*; 2023-06'),('invalid',()))
        with closing(sqlite3.connect(':memory:'))as db:
            ar.prepare(db)
            db.execute('INSERT INTO articles VALUES (?,?)',('Dry','High winds. Heavy showers.'))
            np.testing.assert_array_equal(ix.lookup(db,'heavy shower','body'),[1])
            self.assertFalse(ix.lookup(db,'dry','body').size)
            for text in ('rain OR snow','"dry" OR a','rain*','a b c d e'):
                with self.assertRaises(ValueError):ix.lookup(db,text,'body')
            with self.assertRaises(ValueError):ix.lookup(db,'rain','other')

    def test_timestamp(self):
        d=sec.DAY;cut=500*d
        stamp=np.array([cut-d-1,cut-d,cut-1,cut,cut+1],dtype=np.int64)
        x=sec.evidence(stamp,cut,d)
        self.assertEqual(x,sec.evidence(stamp[:3],cut,d))
        self.assertEqual(x['through'],cut-1)
        self.assertEqual(x['values'][:2],[2,1])
        self.assertIsNone(sec.evidence(stamp[3:],cut,d))
        self.assertIsNone(sec.evidence(np.array([cut-10*d]),cut,d))

    def test_asof_rank(self):
        clock=np.array([0,20,30,40,50])
        mask=np.array([0,3,4,1,7],np.uint8)
        groups=[np.array([3,2,1]),np.array([],int),np.array([2,1]),np.array([3])]
        a,b=ix.fastsearch(groups,clock,mask,'rank')
        np.testing.assert_array_equal(a,[1,-1,1,3])
        np.testing.assert_array_equal(b,[3,0,3,1])
        a,b=ix.fastsearch(groups,clock,mask,'recent')
        np.testing.assert_array_equal(a,[3,-1,2,3])
        self.assertTrue(np.all(a!=4))

    def test_payment(self):
        x=np.array([[.2,.3],[-.3,0.],[1,2],[-np.inf,-np.inf]])
        reachable=np.array([True,True,False,True])
        choice,ask=policy.plan(x,reachable)
        np.testing.assert_array_equal(choice,[1,-1,-1,-1])
        np.testing.assert_array_equal(policy.plan(x,reachable,'all')[0],[1,1,-1,-1])
        np.testing.assert_array_equal(policy.plan(x,reachable,'same',choice>=0)[0],choice)
        np.testing.assert_array_equal(ask,[True,True,True,False])
        credit=np.zeros((4,q.K));credit[:,0]=1.;credit[:,1]=-1.
        np.testing.assert_array_equal(policy.vetoes(np.array([1,2,3,0]),credit),[False,True,True,True])

    def test_conservation(self):
        z=dict(p=np.array([[[.6,.4],[.2,.8],[.9,.1]]]))
        y=np.array([1,0])
        shift=np.array([[[0.,1.]],[[0.,0.]],[[0.,0.]]])
        bits=np.array([[3],[0],[0]],np.uint8)
        credit,g=account.split_credit(z,y,shift,np.array([True,True,False]),bits)
        np.testing.assert_allclose(credit.sum(-1),g)
        self.assertGreater(g[0],0.)
        np.testing.assert_allclose(credit[0,:2],g[0]/2.)
        np.testing.assert_array_equal(policy.moved(z['p'],shift[:,0])[0,1:],z['p'][0,1:])
        with self.assertRaises(AssertionError):
            account.split_credit(z,y,shift,np.array([True,True,False]),bits*0)


if __name__=='__main__':unittest.main()
