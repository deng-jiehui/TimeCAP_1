import unittest
from value_querytimeline import (timestamp,next_open,review,TOKYO,US,pairs,jp,date,timedelta)


class TestAvailability(unittest.TestCase):
    def test_prior_to_open(self):
        d=date(2020,5,11);cut=timestamp(d,US,16)
        minutes={(2020,jp.JAPAN):dict(first=cut-1,dates=[])}
        result=next_open(cut,minutes)
        self.assertEqual(result,timestamp(d+timedelta(days=1),TOKYO,9))
        self.assertLess(result,timestamp(d+timedelta(days=1),US,8,30))
        minutes[2020,jp.JAPAN]['first']=cut
        self.assertIsNone(next_open(cut,minutes))

    def test_explicit_holiday(self):
        d=date(2020,5,8);cut=timestamp(d,US,16)
        fake={(2020,jp.JAPAN):dict(first=cut-1,dates=['2020-05-11'])}
        self.assertEqual(next_open(cut,fake),timestamp(date(2020,5,12),TOKYO,9))

    def test_only_both_reports(self):
        left=[dict(date='2020-05-12',time=13,field='cpi',actual=True)]
        right=[dict(date='2020-05-12',ts=15,measure=dict(yield2_change_1=0.1))]
        self.assertEqual(pairs(left,right),[(15,'2020-05-12')])
        self.assertEqual(pairs(left,[]),[])
        self.assertEqual(pairs([dict(left[0],actual=False)],right),[])

    def test_scheduled_is_not_released(self):
        d=date(2020,5,11);cut=timestamp(d,US,16)
        fake={(2020,jp.JAPAN):dict(first=cut-1,dates=[])}
        calendar={2020:dict(posted=cut-1,plans={'Consumer Price Index':dict(dates=['2020-05-12'])})}
        r=review(cut,cut+86400,calendar,fake,[dict(time=cut)],True,[(cut,'p')])
        self.assertTrue(r['inside_reference'])
        for key in ('before_open','past_pair','old_print','all_known_inputs','known_response_to_future'):
            self.assertFalse(r[key])


if __name__=='__main__':unittest.main()
