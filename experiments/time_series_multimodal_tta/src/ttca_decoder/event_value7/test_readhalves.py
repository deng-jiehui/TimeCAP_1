import unittest
from unittest.mock import patch
import value_readhalves as half


class SharedWork(unittest.TestCase):
    def setUp(self):
        self.queue={str(i):('p'+str(i),2)for i in range(11)}
        self.parts=half.split(self.queue)
        self.replies=[{k:[.6,.4]for k in g}for g in self.parts]

    def test_exact_partition_stable_order(self):
        self.assertEqual(half.split(dict(reversed(list(self.queue.items())))),self.parts)
        self.assertEqual([len(b)for b in self.parts],[6,5])
        self.assertEqual(set(self.parts[0])&set(self.parts[1]),set())
        self.assertEqual(set(self.parts[0])|set(self.parts[1]),set(self.queue))
        self.assertEqual(half.split({}),({},{}))

    def test_rebuilds_original_keys(self):
        self.assertEqual(list(half.join(self.queue,self.replies)),list(self.queue))
        self.assertEqual(half.join(self.queue,self.replies[::-1]),half.join(self.queue,self.replies))

    def test_overlap_gap_or_bad_probabilities_rejected(self):
        a,b=self.replies
        with self.assertRaises(AssertionError):half.join(self.queue,[a,b,a])
        with self.assertRaises(AssertionError):half.join(self.queue,[a])
        b[next(iter(b))]=[.4,.3]
        with self.assertRaises(AssertionError):half.join(self.queue,[a,b])

    def test_tamper_in_receipt_rejected(self):
        a=self.replies[0]
        r=dict(spec=1,part=0,digest=half.digest(a),answers=a)
        with patch.object(half,'read',return_value=r):
            self.assertEqual(half.checked('fake',1,0,self.parts[0]),r)
            with self.assertRaises(AssertionError):half.checked('fake',2,0,self.parts[0])
            a[next(iter(a))]=[.7,.3]
            with self.assertRaises(AssertionError):half.checked('fake',1,0,self.parts[0])


if __name__=='__main__':unittest.main()
