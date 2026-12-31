"""No target data: timestamp and release-pair invariants for the extended search."""
from value_bulletin import snapshot,horizon,parse_num,ROWS,OPTIONAL,CHANGES,H,np
from value_publications import listing,permitted,signature
from value_horizon import correction
from value_frontier import split
import unittest


def line(k,v):
    cells=[str(x).rjust(3)for x in v]
    return (' '+k+' '+''.join(cells)+' ').encode()


def document(summer=False,second=False):
    names=list(ROWS)
    if summer:names=[k for k in names if k not in ('POS','POZ','TYP')]
    if second:names=names[:9]+list(CHANGES)+names[11:]
    row={k:['']*25 for k in names}
    row['UTC']=[(22+i+1)%24 for i in range(25)]
    row['PPO']=list(range(25))
    row['P06'][1]=80
    row['P06'][7]=42
    row['P06'][13]=77
    return [line(k,v)for k,v in row.items()]


class Archives(unittest.TestCase):
    def test_versions(self):
        for summer in (True,False):
            for new in (True,False):
                rows=document(summer,new)
                f=snapshot(rows,22*H)
                self.assertEqual(f['PPO'][0],'0')
                self.assertEqual(len(f['TP2']),25)
                late=horizon(dict(fields=f,time=22*H),24*H,18)
                np.testing.assert_array_equal(late['PPO'],np.arange(1,19))
                # A six-hour interval ending at origin belongs to the previous day.
                self.assertEqual(late['P06'][5],42.)
                self.assertEqual(late['P06'][11],77.)
                self.assertFalse(np.any(late['P06']==80))

    def test_calendar(self):
        rows=document()
        with self.assertRaises(ValueError):snapshot(rows,21*H)
        with self.assertRaises(ValueError):snapshot(rows+rows[1:2],22*H)
        with self.assertRaises(ValueError):snapshot(rows[:6]+rows[7:],22*H)
        self.assertTrue(np.isnan(parse_num('999','PPO')))
        self.assertTrue(np.isnan(parse_num('','PPO')))
        self.assertEqual(parse_num('100','PPO'),100.)

    def test_issuing(self):
        d=listing('Archive','event','Estimate','Observed level 10',10,'https://example.org/', ['level'],
             np.array([10.]),'public',validity=(11,15))
        r=dict(task='weather_ny',start=11,end=15,cut=11)
        self.assertTrue(permitted(r,d))
        with self.assertRaises(AssertionError):permitted(dict(r,cut=10),d)
        with self.assertRaises(AssertionError):permitted(dict(r,start=15,end=19),d)
        with self.assertRaises(AssertionError):permitted(r,dict(d,measurements=[40.]))

    def test_pair_unchanged(self):
        p=np.array([[[.8,.2],[.1,.9],[.6,.4]]]*3)
        z=dict(p=p,ids=np.arange(3),off=np.zeros_like(p),slope=np.ones_like(p),pred=p.argmax(-1))
        reading=dict(ids=z['ids'],forecast=np.broadcast_to([0.,1.],(3,2,2)),direction=np.ones((3,2,2)),
            innovation=np.ones((3,2,2)),seen=np.array([[1,1],[1,0],[0,1]],bool),
            stamps=np.array([[1,2],[1,0],[0,2]]),reference=np.array([.5,.5]))
        a=correction(z,reading,'pool','current',.5)
        self.assertTrue((a['step'][:,0]>.0).all())
        np.testing.assert_array_equal(a['p'][:,1:],p[:,1:])
        self.assertFalse(a['observed'][:,1:].any())
        np.testing.assert_array_equal(correction(z,reading,'pool','previous',.5)['p'],a['p'])


if __name__=='__main__':unittest.main()
