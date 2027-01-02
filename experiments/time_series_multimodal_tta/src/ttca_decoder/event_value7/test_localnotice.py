"""Same forecast horizon, publication date, clock lag, units and observation safeguards."""
import unittest
import numpy as np
import value_localnotice as n
import value_dailyclimate as c


class Versions(unittest.TestCase):
    def test_days(self):
        a=3*n.DAY
        rows=[dict(available=a-h*n.H,start=a,end=a+n.DAY,page=str(h))for h in (26,6,3,1)]
        # an edition at the delay boundary is inaccessible
        self.assertEqual(n.select(rows,range(4),a,a,a+n.DAY,n.H),[2,1,0])
        self.assertEqual(n.select(rows,range(4),a,a,a+n.DAY),[3,1,0])
        self.assertEqual(n.select(rows,range(4),a,a+n.DAY,a+2*n.DAY),[-1]*3)
        self.assertEqual(n.select(rows,range(4),a-n.DAY,a,a+n.DAY),[0,-1,-1])

    def test_inconclusive(self):
        a=3*n.DAY
        rows=[dict(available=a-1,start=a,end=a+n.DAY,page=str(k))for k in range(2)]
        self.assertEqual(n.select(rows,range(2),a,a,a+n.DAY),[-1]*3)

    def test_sign(self):
        x=np.array([[1.,1.],[0.,1.],[np.nan,1.],[0.,np.nan]])
        wet,km,y=n.metrics(x).T
        self.assertTrue(np.isnan(y[2:]).all())
        self.assertAlmostEqual(y[0],-y[1])
        self.assertGreater(y[0],0.)

    def test_traces(self):
        self.assertEqual(c.measured('T'),(None,1))
        self.assertEqual(c.measured('0.00'),(0.,0))
        self.assertEqual(c.measured('MM'),(None,None))

    def test_light_is_distinct(self):
        text='THE FOLLOWING WEATHER WAS RECORDED TODAY.\n LIGHT RAIN\n FOG\nRELATIVE HUMIDITY'
        self.assertEqual(c.forecast(text,'TODAY'),[1,0,0,0,0,1])
        self.assertIsNone(c.forecast(text,'YESTERDAY'))
        self.assertEqual(c.forecast(text.replace('LIGHT','HEAVY'),'TODAY')[:3],[1,1,1])

    def test_weather_clock(self):
        t=int(c.datetime(2013,5,3,21,8,tzinfo=c.UTC).timestamp())
        buf=(b'144\nCDUS41 KOKX 032108\nCLINYC\nCLIMATE REPORT\nNWS\n508 PM EDT FRI MAY 3 2013\n'
           b'THE CENTRAL PARK NY CLIMATE SUMMARY FOR MAY 3 2013...\nVALID TODAY AS OF 0400 PM LOCAL TIME.\n'
           b'PRECIPITATION (IN)\n  TODAY   0.02\n')
        def parse(raw):return c.statement(c.issue('CLINYC','q',0,t,raw))
        self.assertEqual(parse(buf)['until'],'16:00')
        self.assertEqual(parse(buf)['values'][6],.02)
        with self.assertRaises(ValueError):parse(buf.replace(b'0400',b'0800'))
        with self.assertRaises(ValueError):parse(buf.replace(b'FOR MAY 3',b'FOR MAY 2'))

    def test_miss(self):
        group=[dict(available=x)for x in [3,6,6,14]]
        out=c.choose(group,range(4),np.array([3,6,7,14,15,15+c.MAXAGE]),0)
        self.assertEqual(out.tolist(),[-1,0,-1,-1,3,-1])


if __name__=='__main__':unittest.main()
