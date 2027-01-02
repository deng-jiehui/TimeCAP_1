import unittest
from value_clueheader import np,masked,LABEL,ARMS_TEXT


class Header(unittest.TestCase):
    def test_selection(self):
        a=masked(dict(actions=ARMS_TEXT,take=np.zeros((6,len(ARMS_TEXT)))))
        np.testing.assert_array_equal(a.sum(1),np.ones(6,int))
        self.assertTrue(a[:,ARMS_TEXT.index(LABEL)].all())

    def test_unexpected_order(self):
        with self.assertRaises(AssertionError):
            masked(dict(actions=tuple(reversed(ARMS_TEXT))))


if __name__=='__main__':unittest.main()
