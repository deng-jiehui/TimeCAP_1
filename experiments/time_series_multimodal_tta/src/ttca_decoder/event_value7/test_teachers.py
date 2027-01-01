"""Audit both clocks independently; no historical observation is a feature at the time it resolves."""
import unittest
from unittest.mock import patch
import numpy as np
import value_teacherlog as g
import value_hypotheses as j


class Receipts(unittest.TestCase):
    def test_has_settled(self):
        ids=np.array(['x','y','z'])
        u=dict(ids=ids,end=np.array([6,8,9]))
        ix=np.array([0,1,2])
        def view(values,stamp,cut):
            d=dict(ix=ix,ids=ids,available0=np.array(stamp),x0=np.array(values).reshape(3,1,1))
            with patch.object(g,'load',return_value=d),patch.object(g,'data',return_value=u),\
                 patch.object(g,'menu',return_value=[('k','a','s')]),patch.object(g,'limit',return_value=18):
                return list(g.settle('t',ix,cut))[0]
        a=view([1.,2.,3.],[6,10,15],10)
        b=view([1.,-500.,500.],[6,10,13],10)
        for x,y in zip(a[1:],b[1:]):np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(a[2],[6,0,0])
        np.testing.assert_array_equal(a[1].ravel(),[1.,np.nan,np.nan])
        with self.assertRaises(AssertionError):view([1.,2.,3.],[6,10,15],9)
        with self.assertRaises(AssertionError):view([1.,2.,3.],[6,10,15],19)

    def test_hour_ends(self):
        clock=np.arange(25)*g.H+4
        q=np.arange(25.)[:,None]
        a,t=g.station_window(clock,q,clock[:1])
        self.assertEqual(t[0],clock[23]+g.DELAY)
        np.testing.assert_array_equal(a.ravel(),np.arange(24.))
        q[-1]=9999.
        b,_=g.station_window(clock,q,clock[:1])
        np.testing.assert_array_equal(a,b)
        b,t=g.station_window(clock[:19],q[:19],clock[:1])
        self.assertEqual(t[0],0)
        self.assertTrue(np.isnan(b).all())

    def test_tape(self):
        a=np.arange(36)*5*g.MINUTE+50*g.H
        p=np.arange(len(a))+1.
        x,t=g.market_window(a,p,a[:1],a[24:25])
        p[25:]=999999.
        q,k=g.market_window(a,p,a[:1],a[24:25])
        np.testing.assert_array_equal(x,q)
        np.testing.assert_array_equal(t,k)
        self.assertEqual(t[0],a[24])
        self.assertEqual(x[0,0,0],2400.)

    def test_release_order(self):
        with patch.object(g,'release',return_value=[(1,5.),(3,6.),(4,7.),(4,9.),(6,11.)]):
            x,stamp=g.bulletins('x',[1,3,4,6],[3,5,6,8])
        np.testing.assert_array_equal(stamp,[3,0,6,0])
        np.testing.assert_array_equal(x.ravel(),[6.,np.nan,11.,np.nan])

    def test_safe_expression(self):
        q=np.zeros((40,24,len(g.FIELDS[g.SURFACE])))
        q[::2,3,0]=1.
        q[2]=np.nan
        m=[((g.SURFACE,'ST','t'),q,np.isfinite(q[:,0,0]).astype(int))]
        self.assertEqual(j.assay(m,'STOP')[0],'stop')
        self.assertEqual(j.assay(m,'0 | max(drops)')[0],'format')
        self.assertEqual(j.assay(m,'2 | max(drops)')[0],'unknown')
        self.assertEqual(j.assay(m,'1 | __import__("os")')[0],'format')
        self.assertEqual(j.assay(m,'1 | mean(frozen)')[0],'unsupported')
        self.assertEqual(j.assay(m,'1 | max(drops)')[0],'ok')
        np.testing.assert_array_equal(j.assay(m,'1 | max(drops)')[3][:4],[1.,0.,np.nan,0.])


if __name__=='__main__':unittest.main()
