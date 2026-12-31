"""Public-data contracts with synthetic clocks. No label access, network, or accelerators."""
import unittest
import numpy as np
from value_frontier import split,summarize
from value_marketwire import sample,recent
from value_raster import motion,observe,SITES,SIZE,mesh
from value_windowfeed import delayed,from_issue
from value_mosaic import contents
from value_last import linked


class Reports(unittest.TestCase):
    def test_new(self):
        docs={str(i):dict(ts=t,content=s)for i,(t,s)in enumerate(((40,'a'),(50,'a'),(50,'b'),(99,'c')))}
        x=dict(cut=100,items=['2','3','1','0'])
        self.assertEqual(split(x,docs,50),(['2','3'],['0']))
        docs['3']['ts']=100
        with self.assertRaises(AssertionError):split(x,docs,50)

    def test_aggregation(self):
        docs={k:dict(url='https://example.org/'+k,ts=i)for i,k in enumerate(('a','b'),1)}
        q=np.array([[.2,.1],[.3,.5]])
        s=summarize(q,list(docs),docs,3600)
        self.assertAlmostEqual(s[1][0],np.log(2.))
        np.testing.assert_array_equal(s[2],q.max(0))
        for col in range(2):
            o=summarize(q[:,col:col+1],list(docs),docs,3600)
            np.testing.assert_allclose([v[0]for v in o],[v[col]for v in s])

    def test_printed_window(self):
        day=86400
        start=6*day
        sample=dict(ts=start-2*day,issued=start-2*day-2000,issuer='regional',region='X',uid='d',
                   spans=[dict(field='TEMP',token=str(temperature),end=start+diff)
                         for temperature,diff in ((10,-day),(50,0),(30,day))])
        obj=dict(lookup={'X':{str(start-day):[None,'d']}},documents={'d':sample})
        a,x,trace=from_issue(obj,'X',start-day,start-day)
        b,y,trace2=from_issue(obj,'X',start-day,start)
        self.assertEqual(a,b)
        self.assertEqual(trace,trace2)
        self.assertEqual(x[1]['TEMP max'],10.)
        self.assertEqual(y[1]['TEMP max'],50.)
        sample['ts']=start-day
        with self.assertRaises(AssertionError):from_issue(obj,'X',start-day,start)

    def test_no_receipt(self):
        a=np.array([10,20,20,40])
        out=delayed(a,np.array([[1],[2],[3],[4]]),a-1)
        np.testing.assert_array_equal(out['times'][:,0],[0,9,9,19])
        np.testing.assert_array_equal(out['values'][:,0,0],[np.nan,1,1,3])

    def test_minute_cut(self):
        clock=np.array([35000,36000,37000])
        val,t=sample(clock,np.array([1,2,3]),np.array([34000,35000,35800,36999,37000]))
        np.testing.assert_array_equal(t,[0,35000,0,0,37000])
        np.testing.assert_array_equal(val,[np.nan,1,np.nan,np.nan,3])
        ticks=np.arange(1,800)*60
        price=np.exp(ticks/1.e5)
        x,stamp=recent(ticks,price,np.array([44000]))
        price[ticks>44000]=1.e8
        y,when=recent(ticks,price,np.array([44000]))
        np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(stamp,when)
        self.assertTrue((when<=44000).all())
        self.assertTrue(np.isfinite(x).all())

    def test_field(self):
        for site in SITES:
            b,r,_,_=mesh(site)
            self.assertLess(r.min(),1.)
            grid=np.zeros((2600,6000),dtype=np.uint8)
            obs,cloud=observe(grid,site)
            self.assertEqual(sum(obs.values()),0.)
            grid[b][r<=3.]=12
            event,_=observe(grid,site)
            self.assertGreater(event['fraction within 10 km at 20 dBZ'],0.)
            self.assertEqual(event['fraction within 10 km at 35 dBZ'],0.)
            self.assertEqual(motion(cloud,cloud),(0.,0.,0.))
        a=np.zeros((SIZE,SIZE))
        a[35:48,39:52]=1.
        b=np.roll(a,(2,11),(0,1))
        self.assertEqual(motion(a,b)[:2],(2.,11.))
        self.assertEqual(motion(b,a)[:2],(-2.,-11.))

    def test_same_edition(self):
        # Replacing a release with an identical edition cannot create a revision.
        g=np.random.default_rng(2026)
        train=dict(x=g.normal(size=(84,2,4)),p=np.full((84,2),.5),y=g.integers(2,size=84))
        a=np.repeat(g.normal(size=(5,1,4)),2,1)
        out=linked(train,dict(x=a,p=train['p'][:5]))
        for v in out.values():np.testing.assert_allclose(v[:,0],v[:,1],atol=1.e-11)


if __name__=='__main__':unittest.main()

