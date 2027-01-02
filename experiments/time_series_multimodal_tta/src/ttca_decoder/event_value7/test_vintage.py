"""Time and revision safeguards for public price estimates, no network or target outcomes."""
import unittest
from datetime import date,datetime
from value_vintage import published,previous,rows,first_statement,TITLES,ZONE


class ArchivedReleases(unittest.TestCase):
    def test_cross_year(self):
        self.assertEqual(published('01/13',date(2020,12,1)),date(2021,1,13))
        self.assertEqual(previous(date(2021,1,13)),date(2020,12,1))
        with self.assertRaises(ValueError):published('11/12',date(2020,12,1))

    def test_not_axis(self):
        chart=dict(chart=dict(subcaption='2020-12'),dataset=[
              dict(seriesname=k,data=[dict(value='')])for k in (*TITLES,*('Actual '+k for k in TITLES))],
              categories=[dict(category=[dict(label='01/11')])])
        chart['dataset'][4]['data']=[dict(value='0.4',tooltext='Actual CPI{br}01/13{br}0.4{br}demo')]
        r,=rows(chart)
        self.assertTrue(r['actual'])
        self.assertEqual(r['date'],'2021-01-13')
        self.assertEqual(datetime.fromtimestamp(r['time'],ZONE),datetime(2021,1,15,tzinfo=ZONE))

    def test_both_readings_use_same_edition(self):
        row=dict(date='2021-01-13',period='2020-12-01',value=.4)
        m=date(2021,1,1);p=previous(m);old=previous(p)
        idx={(m,p):100.4,(m,old):100.,(p,old):200.,(date(2021,2,1),p):300.}
        plan={2021:dict(plans={'Consumer Price Index':dict(dates=[row['date']])})}
        c=first_statement(row,idx,plan)
        self.assertTrue(c['matched_plan'])
        self.assertAlmostEqual(c['discrepancy'],0.,places=10)


if __name__=='__main__':unittest.main()
