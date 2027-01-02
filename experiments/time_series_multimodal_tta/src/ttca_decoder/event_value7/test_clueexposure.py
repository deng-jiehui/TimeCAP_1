import unittest
from value_clueexposure import (np,earlier,compare,evidence,ACTUAL,PLACEBO,FIELD,PUBLIC,BOTH,tag)


class Exposure(unittest.TestCase):
    def test_horizon(self):
        z=dict(ids=[1,2],times=np.array([5,6]),start=np.array([5,7]))
        d=dict(end=np.array([3,4]),times=np.array([1,2]),start=np.array([1,3]))
        h=dict(ids=z['ids'],history=[dict(index=[0,1]),dict(index=[1,0])])
        np.testing.assert_equal(earlier(z,d,h)[1],[[False,True],[False,True]])
        d['end'][1]=5
        with self.assertRaises(AssertionError):earlier(z,d,h)

    def test_prose(self):
        a=dict(code='O1 M2',status=FIELD,axis=1,topic='CLoud',phrase='rainfall')
        b=dict(code='',status=PUBLIC,axis=0,topic='cloud',phrase='amount')
        r=compare(a,b)
        self.assertEqual((r['meter'],r['shared'],r['either_common'],r['topic'],r['orientation']),(0,1,1,0,0))

    def test_source_has_own_index(self):
        d=dict(actions=[tag(x,BOTH)for x in (ACTUAL,PLACEBO)],
            take=np.array([[5,5],[5,5],[-1,5]]),news=np.array([[0,1],[0,0],[0,1]]))
        a,b=evidence(d,PLACEBO)
        np.testing.assert_equal(a,[1,1,0]);np.testing.assert_equal(b,[1,0,0])


if __name__=='__main__':unittest.main()
