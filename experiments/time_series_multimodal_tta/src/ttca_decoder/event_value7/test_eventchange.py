import unittest
from value_eventchange import np,vi,find,predecessor,paired,describe,REPORT


class Freshness(unittest.TestCase):
    def test_prior(self):
        clock=np.array([10,20,20,30,40,50,60])
        np.testing.assert_equal(predecessor(clock),[-1,0,0,-1,3,4,5])
        x=np.array([1.,3.,4.,5.,5.,6.,8.])
        at=np.array([2,11,11,29,33,35,35])
        d=paired(x[:,None],at[:,None],clock)
        np.testing.assert_equal(d[:,0],[np.nan,2.,3.,np.nan,np.nan,1.,np.nan])
        with self.assertRaises(AssertionError):paired(x[:,None],clock[:,None],clock)

    def test_missing(self):
        x=np.array([1.,np.nan,2.,3.])
        d=paired(x[:,None],np.array([1,0,5,7])[:,None],np.array([2,4,6,9]))
        np.testing.assert_equal(d[:,0],[np.nan,np.nan,np.nan,1.])

    def test_identical_terms(self):
        words={vi.signature('same expression'):np.array([.2,.9])}
        requests=[{'x':'same expression','y':'same expression','z':''}for _ in range(3)]
        v=find(words,requests,np.eye(2),('x','y','z'),np.array([[1,1],[1,0],[0,0]],bool))
        np.testing.assert_equal(v['position'],[[1,1,-1],[0,0,-1],[-1,-1,-1]])
        np.testing.assert_equal(v['asked'].sum(1),2)
        np.testing.assert_equal(v['counts'],[2,1,0])

    def test_no_amplitude(self):
        d=dict(stat=REPORT,service='Reports',subject='Area A',quantity='condition',value=2,truth=0)
        self.assertEqual(describe(d),describe(d|dict(value=-1,truth=1)))


if __name__=='__main__':unittest.main()
