import unittest
from value_meetingverify import correct


class Cover(unittest.TestCase):
    def test_spacing(self):
        a=['Release B a n k o f J a p a n today','Page B a n k o f J a p a n']
        self.assertEqual(correct(a),['Release Bank of Japan today',a[1]])
        self.assertNotEqual(correct(a)[0],a[0])

    def test_first_page(self):
        with self.assertRaises(ValueError):correct(['Other','A study on Bank of Japan'])
        with self.assertRaises(ValueError):correct(['Xbank of JapanX','Bank of Japan'])


if __name__=='__main__':unittest.main()
