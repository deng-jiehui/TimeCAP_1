import unittest
from value_binding import validation,timing


class Binding(unittest.TestCase):
    def test_inconsistent(self):
        q='NSXUSD intraday bid movement last 5 minutes, high trading range'
        r=validation(q,'AUDJPY','Australian dollar during the last 240 minutes before cutoff')
        self.assertTrue(r['issuer']and r['interval'])
        r=validation(q,'NSXUSD','Nasdaq 100 during the last 10 minutes')
        self.assertTrue(r['interval']and not r['issuer'])
        r=validation(q,'NSXUSD','Nasdaq 100 during the last 5 minutes')
        self.assertFalse(r['interval']or r['issuer'])

    def test_window(self):
        self.assertEqual(timing('forecast hours 6 to 12'),{('forward',6,12)})
        self.assertTrue(validation('KEWR forecast hours 6 to 12','KEWR','hours 0 to 24')['interval'])
        self.assertFalse(validation('heavy rain','KEWR','hours 0 to 24')['issuer'])


if __name__=='__main__':unittest.main()
