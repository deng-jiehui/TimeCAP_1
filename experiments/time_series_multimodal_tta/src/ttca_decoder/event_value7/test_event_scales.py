"""Issued windows, corpus counts, abstention, and marginal preservation."""
import unittest
import numpy as np
from value_sensors import from_prices,summarize,H
from value_speechbank import weights,ids,tokens,encode
from value_partition import move,matrix,partitions,proportions,signal,data_offsets
from value_outline import parse
from value_earmarks import match_literal


class TestSensors(unittest.TestCase):
    def test_repeat_is_not_fresh(self):
        ts=np.arange(1,8)*300+10
        quotes=np.array([[100.,101.,100.,101.,100.,101.,100.]])
        x,ok=from_prices(quotes,ts[None])
        self.assertTrue(ok[0])
        self.assertEqual(x['absolute log return percent'][0],0.)
        self.assertGreater(x['root sum of squared returns'][0],0.)
        ts[1:4]=ts[0]
        v,ok=from_prices(quotes,ts[None])
        self.assertFalse(ok[0])
        self.assertTrue(all(np.isnan(s[0]) for s in v.values()))

    def test_valid_windows(self):
        fields=[('TEMP',d,'22')for d in range(0,24,3)]
        fields += [('RAIN',0,'C'),('SNOW',12,'D'),('RAIN',24,'D'),
                   ('QPF 12HR',0,'7.0'), ('QPF 12HR',12,'.2'), ('QPF 12HR',24,'.4')]
        doc={'spans':[dict(field=f,end=h*H,token=v)for f,h,v in fields]}
        r=summarize(doc,0)
        self.assertAlmostEqual(r['precipitation inches sum over 24h'],.6)
        self.assertAlmostEqual(r['rain reported with qpf 12hr total'],.2)
        self.assertAlmostEqual(r['snow reported with qpf 12hr total'],.4)
        self.assertEqual(r['rain mentions'],1)

    def test_full_text(self):
        c=tokens('Nikkei 225, rain Rain. Rain!')
        self.assertEqual(c['rain'],3)
        self.assertEqual(c['nikkei'],1)
        w=weights(np.array([1,1,2]),3)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertLess(w[0],w[-1])
        d=dict(index={'x':0},cuts=[10],indptr=[0,2],rows=np.array([1,0]),time=np.array([1,10]))
        with self.assertRaises(AssertionError):ids(d,'x',10)

    def test_trigger(self):
        self.assertEqual(parse('STOP'),('stop','',''))
        self.assertEqual(parse('rain; ice; thunder')[0],'invalid')
        self.assertEqual(parse('NWS OKX; rain showers'),('search','NWS OKX','rain showers'))
        rows=[dict(issuer=s,kind='market',title='proxies',axis=a+' minutes before cutoff',term='range')
              for s,a in [('NSXUSD','30'),('NSXUSD','60'),('UDXUSD','30')]]
        np.testing.assert_equal(match_literal('NSXUSD 30 min change',rows),[1,0,0])


class TestPartition(unittest.TestCase):
    def test_symmetry_and_no_cross_effect(self):
        self.assertEqual(len(list(partitions(2))),1)
        self.assertEqual(len(list(partitions(3))),6)
        p=np.array([[.21,.53,.26],[.4,.0,.6]])
        for j,(a,b)in enumerate(partitions(3)):
            selected=sorted(a+b);other=sorted(set(range(3))-set(selected))
            q=move(p,j,np.array([2.,0.]))
            np.testing.assert_allclose(q[:,selected].sum(1),p[:,selected].sum(1))
            np.testing.assert_equal(q[:,other],p[:,other])
            np.testing.assert_equal(q[1],p[1])
            if len(a)>1:self.assertAlmostEqual(q[0,a[0]]/q[0,a[1]],p[0,a[0]]/p[0,a[1]])
            if len(b)>1:self.assertAlmostEqual(q[0,b[0]]/q[0,b[1]],p[0,b[0]]/p[0,b[1]])
            np.testing.assert_equal(move(p,j,0.),p)

    def test_no_credit_outside_comparison(self):
        p=np.full((3,3),1./3)
        r,i,e=signal(p,np.array([0,1,2]))
        j=list(partitions(3)).index(((0,),(2,)))
        self.assertEqual(r[1,j],0.)
        self.assertEqual(i[1,j],0.)
        self.assertGreater(e[1,j],0.)
        np.testing.assert_allclose(proportions(p)[0][:,j],.5)

    def test_previous_is_strictly_before(self):
        np.testing.assert_equal(data_offsets(np.array([1,2,2]),np.array([3,3,4])),[-1,0,0,2,2,4])


if __name__=='__main__':
    unittest.main()
