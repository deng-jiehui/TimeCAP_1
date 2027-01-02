import unittest
import numpy as np
from datetime import date,datetime,timedelta
import value_twinaudit as audit
import value_requestfacts as f
import value_monthlymail as source
import value_japanrelease as prices


class Requests(unittest.TestCase):
    def test_reverse_terms_are_not_a_new_entity(self):
        q=audit.framing('radar growth', 'LOWER radar growth')
        self.assertTrue(q['repeated'])
        self.assertFalse(audit.framing('radar growth','rain rate')['repeated'])

    def test_scope(self):
        html=b'<a href="https://example.com/pdf/20201120_no1295.pdf">other</a>'
        own=b'<a href="/info/mail/pdf/20201120_no1295.pdf">own</a>'
        self.assertEqual(source.catalogue(html+own+own),[source.PILOT])
        with self.assertRaises(AssertionError):source.local('../20201120_no1295.pdf')

    def test_price_period(self):
        text='消費者物価指数(全国:平成31年1月分)○生鮮食品を除く総合指数は100.3と,1年前に比べ0.2%の下落。'
        row=prices.extract(text)
        self.assertEqual(row['numbers'],{'ex_fresh':-.2})
        self.assertEqual(row['period'],'2019-01-01')
        self.assertIsNone(prices.extract(text.replace('全国','東京都区部')))
        self.assertIsNone(prices.extract(text.replace('1月分','平均')))

    def test_late_or_wrong_number(self):
        d=prices.posted(date(2020,11,20));s=source.PILOT
        title='統計メールニュースNo.1295(2020.11.20)'
        self.assertEqual(prices.validate(s,title,'',d,d)[0],'metadata')
        self.assertEqual(prices.validate(s,title.replace('1295','1294'),'',d,d)[0],'different issue')
        self.assertEqual(prices.validate(s,title,'',d-timedelta(hours=1),d-timedelta(seconds=1))[0],
                         'not national monthly')

    def test_day_visible(self):
        t=datetime(2021,9,1,16,tzinfo=f.plans.ZONE)
        clock=int(t.timestamp())
        plan={2021:dict(posted=clock,plans={'Consumer Price Index':{'dates':['2021-09-01','2021-09-12']}})}
        self.assertIsNone(f.next_planned(clock,plan))
        self.assertEqual(f.next_planned(clock+1,plan),(11,date(2021,9,12),clock))

    def test_linear_contraction(self):
        points=np.array([[-1.,0.],[0.,-1.],[0.,1.],[1.,0.]])
        constant=np.zeros(4)
        r=f.interpolate(points,constant,constant,-points[:,0],-points[:,1])
        np.testing.assert_allclose(r,[2*f.KNOT,2*6.112*f.KNOT,0.,6.112],atol=1.e-10)
        self.assertIsNone(f.interpolate(points*0.,constant,constant,constant,constant))

    def test_uniform_wind(self):
        points=np.array([[0.,10.],[0.,-10.],[10.,0.],[-10.,0.]])
        c=np.full(4,1.)
        a=f.interpolate(points,c,c,c,c)
        self.assertLess(np.max(abs(a[:3])),1.e-9)

if __name__=='__main__':
    unittest.main()
