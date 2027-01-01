"""Source clock, placebo availability, and field-wise odds safety."""
import unittest
from value_euroclose import parse,positions,HISTORY,DELAY,LATER
from value_regionalfit import np,changes,DAY,MAXIMUM
from value_jurors import agreed,LABELS


class NewRecords(unittest.TestCase):
    def test_live_clock(self):
        d=np.arange(HISTORY+11)*DAY
        c=d[-1]+DELAY
        times=np.array([c,c+1,c+6*DAY])
        i,on=positions(d,times,0)
        self.assertEqual(i[:2].tolist(),[len(d)-2,len(d)-1])
        self.assertEqual(on.tolist(),[True,True,False])
        later,_=positions(d,times,LATER)
        np.testing.assert_array_equal(later[:2],i[:2]-1)

    def test_nonmonotone(self):
        a='window.chart_data = [[86400000,1],[172800000,2]];'
        x,y=parse(a+a)
        np.testing.assert_array_equal(x,[DAY,2*DAY])
        np.testing.assert_array_equal(y,[1.,2.])
        for t in (a.replace('86400000','1'),a.replace('172800000','86400000'),a+a.replace(',2]',',3]')):
            with self.assertRaises(ValueError):parse(t)

    def test_consensus(self):
        self.assertEqual(agreed([.8,.1,.1],[.1,.1,.8]),'direct')
        self.assertEqual(agreed([.8,.1,.1],[.8,.1,.1]),LABELS[-1])
        self.assertEqual(agreed([.5,0,.5],[.1,.1,.8]),LABELS[-1])

    def test_no_answer(self):
        y=(np.arange(120)%3)
        x=np.column_stack((y,np.full(len(y),np.nan)))
        c=np.ones((len(y),1));p=np.ones((len(y),3))/3.
        a=np.array([[1.,0.],[10.,1.],[np.nan,0.]])
        r,_,ok=changes(x,a,c,c[:3],p,y)
        self.assertTrue(np.all(r[~ok]==0.))
        self.assertTrue(np.all(np.abs(r)<=MAXIMUM))
        self.assertGreater(r[1,0,2],0.)
        self.assertTrue((r[2]==0.).all())
        a[1]=0.
        b=changes(x,a,c,c[:3],p,y)[0]
        np.testing.assert_array_equal(r[0],b[0])
