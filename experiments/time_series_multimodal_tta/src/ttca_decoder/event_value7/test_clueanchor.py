import unittest
from value_clueanchor import concepts,contains


class Names(unittest.TestCase):
    def test_acronym(self):
        v=concepts('BOJ rates','Bank of Japan statement')
        self.assertEqual(v,(('bank of japan','boj'),))
        self.assertTrue(contains('BOJ / policy',v))
        self.assertTrue(contains('Bank OF Japan',v))
        self.assertFalse(contains('Japan market',v))

    def test_repetition(self):
        self.assertTrue(contains('issuer abc',concepts('ABC activity','ABC data now')))
        self.assertFalse(contains('abcxyz',concepts('ABC activity','ABC data now')))

    def test_foreign_name(self):
        v=concepts('Airport weather','Airport visibility')
        self.assertEqual(v,())
        self.assertFalse(contains('airport',v))

    def test_expansion_without_filler(self):
        self.assertTrue(contains('Port of Tallinn',concepts('PT arrivals','Port of Tallinn now')))


if __name__=='__main__':unittest.main()
