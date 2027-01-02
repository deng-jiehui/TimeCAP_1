import unittest
from unittest.mock import patch
import value_meetingbook as m
import numpy as np


class Indices(unittest.TestCase):
    def test_selection_preserves_order(self):
        a=np.array([0,2,5,5,7])
        np.testing.assert_equal(m.covers([1,3,2,0],a),[2,3,4,5,6,0,1])
        self.assertEqual(len(m.covers([],a)),0)

    def test_end_window(self):
        body='xyz'*500
        h=dict(published=50,title='title',issuer='issuer',body=body)
        with patch.object(m,'segment',return_value=(h,1480,1499)):
            doc=m.deliver(9)
        self.assertEqual(doc['ts'],50)
        self.assertEqual(doc['excerpt'],body[-m.LIMIT_CHARS:])


if __name__=='__main__':unittest.main()
