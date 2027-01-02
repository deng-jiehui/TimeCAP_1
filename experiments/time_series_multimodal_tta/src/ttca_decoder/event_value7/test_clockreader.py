from value_clockreader import receiving,READERS,np
import unittest


class ReceiptOrder(unittest.TestCase):
    def test_query_is_for_receiver(self):
        first=dict(request=np.array([[3,-1,6]]))
        other=dict(request=np.array([[2,-1,1]]))
        np.testing.assert_equal(receiving(first,other,'auto'),other['request'][0])
        np.testing.assert_equal(receiving(first,other,'agent'),first['request'][0])

    def test_disagreeing_time(self):
        first=dict(request=np.array([[1,-1]]))
        second=dict(request=np.array([[-1,-1]]))
        for k in READERS:
            with self.assertRaises(AssertionError):receiving(first,second,k)


if __name__=='__main__':unittest.main()
