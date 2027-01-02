import unittest
from value_clinicviews import values,np,DAY


class ClinicalCases(unittest.TestCase):
    @staticmethod
    def sample(day,p,c):
        return dict(week=day,percent=p,tests=c,a=int(p*c/100),b=0,id=day,x=p,y=0)

    def test_asof(self):
        a=dict(content='old',available=1000,url='old',day='2017-06-24',
               values=[self.sample('2017-06-24',2,100)])
        b=dict(content='current',available=2000,url='now',day='2017-07-01',
               values=[self.sample('2017-07-01',3,200),self.sample('2017-06-24',4,100),
                       self.sample('2017-06-17',5,100),self.sample('2017-06-10',6,100)])
        before,doc=values([a,b],2000,0)
        self.assertEqual(before[0],2.)
        self.assertTrue(np.isnan(before[3])and np.isnan(before[8]))
        self.assertEqual(doc['current'],'old')
        now,doc=values([a,b],2001,0)
        np.testing.assert_allclose(now,[3.,4.,-1.,4.5,4.2,100.,3.,0.,2.,0.])
        self.assertEqual(doc['old'],'old')
        self.assertEqual(doc['earlier'],1000)
        self.assertIsNone(values([a,b],2000,1000))
        self.assertIsNone(values([a,b],2001+14*DAY,0))
        no_previous,_=values([b],2001,0)
        self.assertTrue(np.isnan(no_previous[8]))
        self.assertEqual(no_previous[3],4.5)

    def test_gap(self):
        d=dict(content='current',available=2000,url='now',day='2017-07-01',
               values=[self.sample('2017-07-01',3,200),self.sample('2017-06-10',6,100)])
        x,_=values([d],2001,0)
        self.assertTrue(np.isnan(x[1:6]).all())
        self.assertTrue(np.isnan(x[8:]).all())


if __name__=='__main__':unittest.main()
