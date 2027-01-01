"""Check version-only restrictions on an archive with unrelated articles and simultaneous issues."""
import unittest
import numpy as np
from value_liveissue import versions,update


class Editions(unittest.TestCase):
    def setUp(self):
        self.records=dict(time=np.array([1,4,7,5,6,5,1,7]),publisher=['a','a','a','b','a','a','a','a'],
                    channel=['discussion','discussion','discussion','discussion','news','news','zone','discussion'])

    def test_identical_times_do_not_resolve_with_future_information(self):
        live,old=versions(self.records,np.arange(8),8)
        self.assertEqual(old,[0,1])
        self.assertEqual(live,[2,3,4,5,6,7])

    def test_no_future_issue_changes_the_past(self):
        ptr,ids,sets=update(self.records,[np.array([0,1]),np.array([0,1,2])],[5,8])
        np.testing.assert_array_equal(ptr,[0,1,2])
        np.testing.assert_array_equal(ids,[1,2])
        self.assertEqual(sets,[{0},{0,1}])

    def test_same_cutoff_not_a_legal_release(self):
        with self.assertRaises(AssertionError):versions(self.records,np.array([2]),7)

    def test_separate_articles_never_invalidated_as_updates(self):
        self.assertEqual(versions(self.records,[4,5],7),([4,5],[]))
        self.assertEqual(versions(self.records,[1,3,6],7),([1,3,6],[]))

    def test_empty_issue(self):
        ptr,ids,sets=update(self.records,[np.array([],int)],[2])
        self.assertEqual(sets,[set()])
        self.assertEqual(len(ids),0)
        np.testing.assert_array_equal(ptr,[0,0])


if __name__=='__main__':unittest.main()
