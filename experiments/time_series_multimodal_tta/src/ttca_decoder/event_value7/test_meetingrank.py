import unittest
from value_meetingrank import np,earlier,basic,best,prefer,REPORT,SUMMARY,RELEASE,MISSING


class Ranking(unittest.TestCase):
    def test_discount_duplicates(self):
        records=dict(first=np.array([0,2,4,6]),key=np.array([2,3,1,2,4,1]))
        answer=earlier([2,1],np.array([0,1]),records)
        np.testing.assert_equal(answer,[4,5])

    def test_old_tie_and_missing(self):
        d=dict(match=np.array([[12,13,-1]]),stamp=np.array([[1,2,0]]),strength=np.array([[.3,.7,0.]]),
            page=np.array([[2,0,-1]]),page_at=np.array([[4,5,0]]),page_sim=np.array([[.3,.9,0.]]),
            scans=np.array([[2,5,0]]),page_count=np.array([[1,6,0]]))
        z=basic(d)
        np.testing.assert_equal(z['source'],[[REPORT,SUMMARY,MISSING]])
        candidates=np.array([3,4])
        prefer(z,0,np.arange(3),RELEASE,candidates,
               (np.array([3,3,4]),np.array([.31,.8,-.1])),np.array([0,0,0,100,110]))
        np.testing.assert_equal(z['source'],[[RELEASE,SUMMARY,RELEASE]])
        np.testing.assert_equal(z['clock'],[[100,5,110]])
        np.testing.assert_equal(z['cost'],[[5,13,2]])

    def test_best(self):
        q=np.eye(3);c=np.array([0,1,2])
        hits,_=best(c,np.array([2,1,0]),np.eye(3),q)
        np.testing.assert_equal(hits,[2,1,0])
        with self.assertRaises(AssertionError):best(c,np.array([-1,0,1]),np.eye(3),q)


if __name__=='__main__':unittest.main()
