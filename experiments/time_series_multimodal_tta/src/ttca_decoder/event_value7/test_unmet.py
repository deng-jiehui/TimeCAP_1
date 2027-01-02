"""Only mechanical checks. Artificial answers are never used as development F1."""
import unittest
from value_unmet import np,align,difference,arrange
from value_reuse import merge,MEASURES,COMMON
from value_repack import canonical
from value_admit import parse,OK,NO,ERR,PART
from value_contact import independent


class DatedEvidence(unittest.TestCase):
    def test_grid(self):
        i,j=align(np.array([1,2,3,6,8]),np.array([2,5,6]))
        np.testing.assert_equal(i,[1,3])
        np.testing.assert_equal(j,[0,2])

    def test_word_novelty(self):
        self.assertEqual(difference('terms facts','facts terms'),[0.,0.,0.])
        self.assertEqual(difference('one two two two','one one'),[.5,.75,.75])
        self.assertEqual(difference('alpha','beta'),[1.,1.,1.])
        with self.assertRaises(ValueError):difference('', 'report')

    def test_bill(self):
        u=arrange('a','test','demo','paper',['first','other'],[[.2,np.nan],[.3,.45]],
                np.array([5,6]),0,np.array([100,120]),2)
        np.testing.assert_equal(u['bill'],[[2,0],[2,2]])
        np.testing.assert_equal(u['when'],[[100,0],[120,120]])
        np.testing.assert_equal(u['row'],[[5,0],[6,6]])

    def test_date_count(self):
        raw=dict(row=np.array([[1,6],[1,0],[1,5],[1,6],[0,0],[8,9]]))
        np.testing.assert_equal(independent(raw,np.arange(5)),[1,2])

    def test_verdict(self):
        self.assertEqual(parse('EXACT: yes'),OK)
        self.assertEqual(parse('partially'),ERR)
        self.assertEqual(parse('partial. YES'),PART)
        self.assertEqual(parse('wrong. the date differs'),NO)
        self.assertEqual(parse('Candidate is exact'),ERR)


class IncrementalAssembly(unittest.TestCase):
    def test_reindex(self):
        vals={'new':10,'old':2}
        self.assertEqual(list(canonical(['old','new'],vals).values()),[10,2])
        with self.assertRaises(AssertionError):canonical(['old','old'],vals)
        with self.assertRaises(AssertionError):canonical(['new','unknown'],vals)

    def test_no_double_accounting(self):
        h={k:np.arange(3)for k in COMMON}
        for k in MEASURES:h[k]=np.array([[1.,2.]]*3)
        h['fitted']=np.array([[.2,.6],[.8,.9]])
        one=([1],[0],h);two=([0],[1],h);m=dict(forms=[[4,2],[5,1]])
        out=merge(m,h,[one,two])
        np.testing.assert_equal(out['gain'],h['gain'][:,::-1])
        np.testing.assert_equal(out['fitted'],h['fitted'][::-1])
        with self.assertRaises(AssertionError):merge(m,h,[one])
        with self.assertRaises(AssertionError):merge(m,h,[one,two,one])
        with self.assertRaises(AssertionError):merge(m,h,[one,([0],[1],h|dict(end=np.arange(3)+1))])


if __name__=='__main__':unittest.main()
