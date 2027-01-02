import unittest
import numpy as np
from value_cluestory import phrase,merge,TOPIC,QUOTE,BOTH


class Search(unittest.TestCase):
    def test_terms_independent_of_provider(self):
        q=dict(topic='heat wave',phrase='regional record temperatures')
        result=phrase(q|dict(status='meter',field=19))
        self.assertEqual(result,phrase(q|dict(status='news')))
        self.assertIsNotNone(result[BOTH])
        self.assertNotEqual(result[TOPIC],result[QUOTE])
        self.assertTrue(all(not x for x in phrase(dict(status='stop')).values()))

    def test_clock_integrity_and_missing(self):
        x=dict(match=np.array([[1,2,-1,-1]]),stamp=np.array([[2,4,0,0]]),times=np.array([7]),
               strength=np.array([[.4,.6,0,0]]),requests=np.array([['a','b','c','']]),scans=np.array([[4,4,4,0]]))
        y=dict(page=np.array([[9,0,2,-1]]),page_sim=np.array([[.4,.7,-.2,0]]),
               page_at=np.array([[3,6,6,0]]),page_count=np.array([[7,7,7,0]]))
        v=merge(x,y)
        np.testing.assert_equal(v['take'],[[1,0,2,-1]])
        np.testing.assert_equal(v['when'],[[2,6,6,0]])
        np.testing.assert_equal(v['cost'],[[11,11,11,0]])
        y['page_at'][0,2]=7
        with self.assertRaises(AssertionError):merge(x,y)


if __name__=='__main__':unittest.main()
