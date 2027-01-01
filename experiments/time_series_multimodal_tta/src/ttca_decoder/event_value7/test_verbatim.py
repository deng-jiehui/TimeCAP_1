import unittest
from value_concordance import count,parse,normalize,reduce_group
from value_cuebook import alphabet,stable
from value_phraseplan import unpack,SUBJECT,LANGUAGE,ASK,ERROR,NO
from value_spanindex import document
from value_spantutor import estimate,exposure,MAXIMUM,LOWER,np


class SpanAudit(unittest.TestCase):
    def test_exact(self):
        body=normalize('Rain. Begins on the plain. Flood warning; rain showers. Raining, fast.')
        self.assertEqual(count(body,'rain'),2)
        self.assertEqual(count(body,'rain begins'),0)
        self.assertEqual(count(body,'rain showers'),1)
        self.assertEqual(count(body,'showers raining'),0)
        self.assertEqual(count(body,'warning rain'),0)
        self.assertEqual(count(body,'flood warning'),1)
        a={'rain':[(0,' rain '),(1,' rain begins '),(2,' rain showers ')]}
        self.assertEqual(set(document(body,a)),{0,2})
        self.assertNotIn('rain begins',list(alphabet(body)))
        self.assertEqual(parse('dew-point rise'),'dew point rise')
        self.assertIsNone(parse('the rain in New York'))

    def test_syntax(self):
        self.assertEqual(unpack('bad | good',SUBJECT),(ERROR,()))
        self.assertEqual(unpack(' Rain showers | rain showers | wind. ',LANGUAGE),(ASK,('rain showers','wind')))
        self.assertEqual(unpack('"Rain Showers"',SUBJECT),(ASK,('rain showers',)))
        self.assertEqual(unpack('STOP',SUBJECT),(NO,()))
        self.assertEqual(unpack('one | two | three | four',LANGUAGE),(ERROR,()))

    def test_release(self):
        self.assertEqual(reduce_group([3,2,1,0],[2,3,5,5],['x','y','z','x'],['d','a','c','b']),(3,2,1))
        d=np.array([[.3,-.6,.4],[-.1,-.2,.2]])
        np.testing.assert_array_equal(stable(d,1)>0,[False,False,True])
        np.testing.assert_array_equal(stable(d,-1)>0,[False,True,False])

    def test_exposure(self):
        m=2*LOWER
        a=np.arange(m);p=np.full(m,.4);x=np.ones(m)
        b,u,n=estimate(x,a,x,p,1)
        self.assertGreater(b,0.)
        mult=np.repeat(a,6)
        b2,u2,n2=estimate(x[mult],a[mult],x[mult],p[mult],1)
        self.assertAlmostEqual(b,b2);self.assertAlmostEqual(u,u2)
        self.assertEqual(n,n2)
        self.assertEqual(estimate(x,a,x,p,-1)[0],0.)
        self.assertEqual(estimate(x,a%2,x,p,1)[0],0.)
        self.assertEqual(estimate(x,a*0-1,x,p,1)[0],0.)
        self.assertTrue((exposure(x,b,u)<=MAXIMUM).all())
