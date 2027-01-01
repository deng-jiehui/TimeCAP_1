"""Real-time availability, response windows, motion signs, and licensed search checks."""
import unittest
import numpy as np
import value_tickbook as tq
import value_cellmotion as cell
import value_momentary as measurements
import value_aftershock as reaction
import value_turntrade as tt
import value_immediate as sensor


class Timeliness(unittest.TestCase):
    def test_clock(self):
        t=1200000;clock=np.array([t])
        dates=t+np.array([-606,-300,-60,0,1,300])
        v=np.array([99.,100.,101.,90.,84.,100.])
        a,h=tq.panel(dates,v,clock);b,j=tq.panel(dates[:3],v[:3],clock)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(h,j)
        self.assertEqual(a[0,-1],101.)
        self.assertEqual(h[0,-1],t-60)

    def test_same_day(self):
        cutoff=np.array([1200000,1200000,1200000])
        ts=cutoff[:,None]+tq.OFFSET[None,:]-tq.LAG
        px=np.tile(np.linspace(100.,103.,len(tq.OFFSET)),(3,1))
        event=cutoff-np.array([3,3,1])*tq.H
        at,val=reaction.quote_response(px,ts,cutoff,event,np.array([True,False,True]))
        self.assertGreater(val[0],0.)
        self.assertTrue(np.isnan(val[1:]).all())
        self.assertTrue((at<cutoff).all())
        self.assertTrue((at[1:]==0).all())

    def test_missing_path(self):
        prices=np.array([[3.,2.,4.,1.],[2.,np.nan,4.,1.]])
        r=measurements.path(prices,3)
        self.assertTrue(all(np.isnan(v[1])for v in r.values()))
        self.assertLess(r['drawdown'][0],0.)
        self.assertAlmostEqual(r['recovery'][0],0.)

    def test_motion(self):
        a=np.array([[0.,0.,1.]])
        b=np.array([[0.,1.,0.]])
        self.assertGreater(cell.movement(a,b)[0,6],0)
        self.assertLess(cell.movement(b,a)[0,7],0)
        self.assertTrue(np.isnan(cell.movement(a,a*0.)[0,7]))
        for site in cell.SITES:np.testing.assert_allclose(cell.geometry(site).sum(1),1.)

    def test_nodata(self):
        n=16;idx=np.arange(n)
        x=np.column_stack((idx,idx*0)).astype(float)
        q=np.tile(x,(3,1))
        z,observed=sensor.normal(q,idx)
        self.assertFalse(observed.any())
        n=64;x=np.arange(float(n)).reshape(-1,1)
        a,_=sensor.normal(x,np.arange(32))
        x[-1]=1.e6
        b,_=sensor.normal(x,np.arange(32))
        np.testing.assert_array_equal(a[:48],b[:48])

    def test_no_label_contrast(self):
        n=100;p=np.full((n,2),.5);y=np.arange(n)%2
        x=np.column_stack((y-.5,.5-y,np.ones(n)))
        beta,gain=sensor.score(p,y,x)
        self.assertGreater(beta[0,1],0.)
        self.assertLess(beta[1,1],0.)
        np.testing.assert_allclose(beta[2],0.,atol=1.e-10)
        self.assertTrue((gain[:,:2]>0).all())
        self.assertLessEqual(np.ptp(sensor.bounded(beta*100.),axis=-1).max(),sensor.BOUND+1.e-8)

    def test_binding(self):
        self.assertEqual(tt.span('last 30 min before release'),('minutes',None,30))
        self.assertEqual(tt.span('forecast hours 0 to 12'),('hours',0,12))
        rows=[dict(code='NWS LAMP KJFK',title='New York City ice',text='peak',axis='forecast hours 0 to 12 after decision'),
             dict(code='SPXUSD',title='S&P 500 proxy',text='net',axis='30 minutes')]
        np.testing.assert_array_equal(tt.explicit('CME S&P 500 30 minutes',rows),[False,False])
        np.testing.assert_array_equal(tt.explicit('KJFK peak',rows),[True,False])
        np.testing.assert_array_equal(tt.qualifier(rows,'KJFK forecast hours 0 to 6')[0],[False,False])
        np.testing.assert_array_equal(tt.qualifier(rows,'SPXUSD last 30 minutes')[0],[False,True])


if __name__=='__main__':unittest.main()
