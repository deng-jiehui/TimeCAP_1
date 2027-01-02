import unittest
from value_wireeffect import np,partition,extract,ADD,LOST,SAME,SKIP,MISS


class Checks(unittest.TestCase):
    def test_account_for_declines(self):
        result=partition(np.array([True]*4+[False]),np.array(['','b','a','','']),
             np.array(['y','n','a','','']),np.array([True,True]+[False]*3))
        for i,g in enumerate((ADD,LOST,SAME,MISS,SKIP)):
            self.assertEqual(np.flatnonzero(result[g]).tolist(),[i])

    def test_unchanged_requires_identity(self):
        with self.assertRaises(AssertionError):
            partition(np.array([True]),np.array(['b']),np.array(['n']),np.array([False]))

    def test_no_swallow(self):
        for x in (True,False):
            with self.assertRaises(AssertionError):
                partition(np.array([True]),np.array(['b']),np.array(['']),np.array([x]))

    def test_namespace(self):
        a={'x_v_C2_res':[1],'x_v_C1_res':[5],'x_r_C2_res':[42]}
        self.assertEqual(extract(a,'C2','x','v'),{'res':[1]})


if __name__=='__main__':unittest.main()
