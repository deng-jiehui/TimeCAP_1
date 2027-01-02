import unittest
from value_meetinggap import attached,DAY,LIFE


class Windows(unittest.TestCase):
    def test_identical_cut(self):
        t=20*DAY
        rows=[{'published':q}for q in [t-LIFE-1,t-LIFE,t-DAY,t-1,t,t+1]]
        self.assertEqual(attached(t,DAY,rows),[2,3])
        self.assertEqual(attached(t,LIFE,rows),[1,2,3])

    def test_duration_capped(self):
        self.assertFalse(attached(12*DAY,12*DAY,[dict(published=DAY)]))


if __name__=='__main__':unittest.main()
