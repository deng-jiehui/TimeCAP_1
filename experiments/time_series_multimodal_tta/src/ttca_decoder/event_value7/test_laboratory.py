import unittest
from value_expansion import symbols
from value_laboratory import codes
from value_ledgerday import grounds,SERVICE


class Laboratory(unittest.TestCase):
    def test_quoted(self):
        self.assertEqual(symbols('AUD/JPY, audjpy, WRONG, XAUUSD'),('AUDJPY','XAUUSD'))
        self.assertEqual(symbols('https://fake.foo'),())
        self.assertEqual(codes('AUDJPY 240 sharp rise'),('AUDJPY',240))
        self.assertEqual(codes('AUDJPY 250 sharp fall'),('',0))
        self.assertEqual(codes('USDJPY 15 sharp rise'),('',0))
        self.assertEqual(codes('AUDJPY 30 and 60'),('',0))

    def test_calendar(self):
        self.assertTrue(grounds('Japan national holiday or officially observed substitute day',SERVICE[0]))
        self.assertFalse(grounds('Japan national holiday or officially observed substitute day 2024',SERVICE[0]))
        self.assertFalse(grounds('Japan national holiday or officially observed substitute day',SERVICE[1]))


if __name__=='__main__':unittest.main()
