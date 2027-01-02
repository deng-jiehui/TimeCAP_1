"""Nightly training replays must not expose a current answer or silently resubmit a bad request."""
import unittest
from value_daychoices import (np,similar,neighbors,stimulus,designs as variants,PLACEBOS,decode,PAID,HIDDEN,FIXED,WHOLE,THEME,
     CLAUSE,REPEAT,COLD,BORROW,TRAINED_TOPIC,TRAINED_WORDS,SPEC,WINDOW,CHOICES,old,measure)

TASK='weather_ny'


def make(text):
    a,b,c=decode(text)
    return dict(status=a,topic=b,phrase=c,raw=text)


def designs(t,current,prior):
    return variants(t,current|dict.fromkeys(PLACEBOS,make('STOP')),prior)


def earlier():
    r=dict(outcome='inconclusive',token='same',gain=.00625,net=-1.)
    return dict(question=make('local convergence | onshore wind change'),truth=1,
             returned={WHOLE:r,FIXED:r},cited=WHOLE,excerpt='sample without labels')


class History(unittest.TestCase):
    def test_matching(self):
        p=np.eye(2)
        a=similar(p,p,p,p)
        np.testing.assert_allclose(a,p)
        np.testing.assert_allclose(similar(p,p,p,-p),0.)
        np.testing.assert_equal(neighbors(np.ones((2,3)),['x','x','y']),[[0,2],[0,2]])
        np.testing.assert_equal(neighbors(np.array([[1,3,2]]),['x']*3),[[1,2]])
        self.assertEqual(WINDOW,2)

    def test_visibility(self):
        h=earlier()
        v=stimulus(TASK,h,PAID)
        blank=stimulus(TASK,h,HIDDEN)
        self.assertEqual(v[-1],blank[-1])
        self.assertIn('same text',blank[1])
        self.assertIn('+6.25',v[1])
        self.assertIn('-1.00',v[1])
        self.assertNotIn('+6.25',blank[1])
        self.assertNotIn('-1.00',blank[1])
        self.assertIn('result: hidden',blank[0])
        self.assertIn('result: '+SPEC[TASK]['classes'][1],v[0])

    def test_replay(self):
        d=designs(TASK,{PAID:make('STOP'),HIDDEN:make('low clouds | cloud height reports')},[earlier()])
        self.assertTrue(d[COLD] and d[BORROW] and not d[WHOLE] and not d[REPEAT])
        a=make('sharp front | sharp front')
        z=designs(TASK,{PAID:a,HIDDEN:a},[])
        self.assertEqual([k for k in CHOICES if z[k]],[REPEAT])
        self.assertEqual(z[REPEAT].casefold().count('sharp front'),1)
        self.assertFalse(old(TASK,make('front 2024 | front 2024')))

    def test_queries(self):
        h=earlier()
        case=h['question']
        d=designs(TASK,{PAID:case,HIDDEN:case},[h])
        self.assertEqual(d[WHOLE],d[BORROW])
        self.assertEqual(d[WHOLE],d[REPEAT])
        self.assertEqual(d[WHOLE],d[COLD])
        self.assertNotIn(case['topic'],d[CLAUSE])
        self.assertNotIn(case['phrase'],d[THEME])

    def test_cross(self):
        h=earlier()['question']
        other=make('coastal low | wave heights on buoys')
        d=designs(TASK,{PAID:h,HIDDEN:other},[])
        self.assertIn(h['topic'],d[TRAINED_TOPIC])
        self.assertIn(h['phrase'],d[TRAINED_WORDS])
        self.assertIn(other['topic'],d[TRAINED_WORDS])
        self.assertIn(other['phrase'],d[TRAINED_TOPIC])
        u=designs(TASK,{PAID:h,HIDDEN:make('STOP')},[])
        self.assertTrue(u[WHOLE] and not u[TRAINED_TOPIC] and not u[TRAINED_WORDS])

    def test_status(self):
        data=dict(requests=np.array([['','yes','yes']]),match=np.array([[-1,-1,123]]),
           key=np.array([['','','x']]),rating=np.zeros((1,3,6)))
        data['rating'][0,2,5]=1.
        r=dict.fromkeys(['specific','brier','net','active'],np.zeros((1,3)))
        s=[measure(TASK,data,r,0,i)['outcome']for i in range(3)]
        self.assertEqual(s,['not submitted','no body','off target'])


if __name__=='__main__':unittest.main()
