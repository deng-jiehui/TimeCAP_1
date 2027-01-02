"""WPC coordinates, time zones, report closure, support windows and conservative geometry."""
import io
import unittest
import zipfile
from datetime import datetime,timezone
import numpy as np
import value_isohyets as i
import value_rainwire as r


def clock(text):return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp())


class Forecast(unittest.TestCase):
    def test_uncertain_date(self):
        t=clock('2013-01-01T00:01')
        buf=b'789\nFXUS04 KWBC 312359\nQPFPFD\nA\nNWS\n700 PM EST MON DEC 31 2012\n'
        row=i.issue('QPFPFD','q',0,t,buf)
        self.assertEqual(row.header,clock('2012-12-31T23:59'))
        self.assertEqual(row.posted,clock('2013-01-01T00:00'))
        self.assertEqual(row.at,t+i.LAG)
        self.assertTrue(i.late(row,t+i.LAG))
        self.assertFalse(i.late(row,t+i.LAG+1))
        with self.assertRaises(ValueError):i.issue('QPFPFD','q',0,t,buf.replace(b'312359',b'310059'))

    def test_interval(self):
        t=clock('2014-12-30T22:00')
        text='VALID DEC 31/0000 UTC THRU JAN 02/0000 UTC\n24HR QP VT 01/00Z\nA\n24HR QP VT 02/00Z\nB'
        self.assertEqual(i.sections(text,t),[(clock('2015-01-01'),'A'),(clock('2015-01-02'),'B')])
        with self.assertRaises(ValueError):i.sections(text.replace('02/00Z','03/00Z'),t)
        with self.assertRaises(ValueError):i.sections(text.replace('24HR','12HR'),t)

    def test_coordinate(self):
        v=i.lonlat(['350731','404072','399005','400999'])
        np.testing.assert_allclose(v,[[ -73.1,35.0],[-107.2,40.4],[-100.5,39.9],[-99.9,40.]])
        with self.assertRaises(ValueError):i.lonlat(['4145','404072'])

    def test_loop(self):
        line=np.array([[-84.,40.],[-84.,44.],[-80.,44.],[-80.,40.],[-84.,40.]])
        t=np.array([[-82.,42.],[-85.,42.],[-84.,41.]])
        out=i.inside([line],t)
        self.assertEqual(out[0,0],1.)
        self.assertEqual(out[1,0],0.)
        self.assertTrue(np.isnan(out[2,0]))
        self.assertAlmostEqual(out[1,1],111.*np.cos(np.radians(42.)))
        self.assertAlmostEqual(out[2,1],0.)

    def test_open(self):
        line=np.array([[-80.,39.],[-80.,42.]])
        t=np.array([[-79.,40.],[-81.,40.]])
        observed=i.inside([line],t)
        self.assertEqual(observed[:,0].tolist(),[1.,0.])
        conflict=i.inside([line,line+np.array([2.,0.])],t)
        self.assertTrue(np.isnan(conflict[0,0]))

    def test_hole(self):
        loop=np.array([[-84.,40.],[-84.,44.],[-80.,44.],[-80.,40.],[-84.,40.]])
        hole=(loop[::-1]-[-82.,42.])*.25+[-82.,42.]
        t=np.array([[-82.,42.],[-83.,42.]])
        self.assertEqual(i.inside([loop,hole],t)[:,0].tolist(),[0.,1.])

    def test_incomplete(self):
        for content in ('','1.00 404072 404072','0.01 404072 xx'):
            with self.assertRaises(ValueError):i.parse(content)

    def test_no_future(self):
        a=r.date(2014,1,1);b=r.date(2014,1,2)
        with io.BytesIO()as buf:
            with zipfile.ZipFile(buf,'w')as z:
                for key in ('201401010000','201401020000'):z.writestr('CLIEWR_'+key+'.txt',b'CLIEWR\n...')
            self.assertEqual(r.inspect(buf.getvalue(),'CLIEWR',a,b)['n'],1)
            with self.assertRaises(ValueError):r.inspect(buf.getvalue(),'CLISFO',a,b)

    def test_chunk(self):
        start=r.date(2014,1,1);end=r.date(2014,1,9)
        batch=list(r.chunks(start,end,3))
        self.assertEqual([b-a for a,b in batch],[r.timedelta(days=k)for k in [3,3,2]])
        self.assertTrue(all(a[1]==b[0]for a,b in zip(batch,batch[1:])))


if __name__=='__main__':unittest.main()
