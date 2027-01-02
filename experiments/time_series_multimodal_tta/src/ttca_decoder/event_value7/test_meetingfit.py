import unittest
from test_cluereplay import scenario
from value_meetingfit import (np,authors,labels,LATER,VALID,TURN,LIMIT,ARMS,ADAPT,MATCH,ACTUAL,
     FORCE_KEY,ONLY,TEXT_MATCH,AUTO_TEXT,replay,RELEASE,MISSING,inspect,tag,MODES)


def example():
    z,v,r,_=scenario()
    n=len(z['ids']);m=len(labels(LATER))
    q=dict(shift=np.zeros((n,m,2)),specific=np.zeros((n,m),bool),
        hit=np.zeros((n,m),bool),key=np.full((n,m),'',dtype='<U5'),
        source=np.full((n,m),MISSING),fresh=np.zeros((n,m),bool))
    return z,v,r,q


class MeetingFit(unittest.TestCase):
    def test_cost_and_fallback(self):
        z,v,r,q=example()
        a,b=replay(VALID,z,v,r,q)
        self.assertEqual(tuple(a),ARMS)
        self.assertEqual(len({tag(m,k)for k in a for m in MODES}),4*len(ARMS))
        for k in a:
            np.testing.assert_array_equal(a[k]['p'],z['p'])
            np.testing.assert_array_equal(a[k]['pred'],z['pred'])
            np.testing.assert_array_equal(b[k]['articles'],b[k]['miss'])
            self.assertFalse(b[k]['active'].any())
            self.assertEqual(b[k]['articles'].sum(),3 if k in (ADAPT,MATCH)else 4)
            self.assertEqual(b[k]['quantities'].sum(),2 if k in (ADAPT,MATCH)else 3)

    def test_controlled_swap(self):
        z,v,r,q=example()
        m=authors(VALID)
        self.assertGreaterEqual(min(m,authors(TURN)),LIMIT)
        q['hit'][:,m]=q['specific'][:,m]=q['fresh'][:,m]=True
        q['key'][:,m]='added';q['source'][:,m]=RELEASE
        q['shift'][:,m]=[-.2,.2]
        a,b=replay(VALID,z,v,r,q)
        for k in (ACTUAL,ADAPT,ONLY):
            np.testing.assert_array_equal(a[k]['changed'],b[k]['articles'])
            np.testing.assert_array_equal(b[k]['new'],b[k]['replaced'])
            np.testing.assert_array_equal(b[k]['key']!='',b[k]['articles'])
        for k in (MATCH,FORCE_KEY,AUTO_TEXT,TEXT_MATCH):
            self.assertFalse(b[k]['new'].any())
            np.testing.assert_array_equal(a[k]['p'],z['p'])
        self.assertFalse(inspect(MISSING,-1,(('a',),)))

    def test_time_mismatch(self):
        z,v,r,q=example()
        r['ids']=r['ids'][::-1].copy()
        with self.assertRaises(AssertionError):replay(VALID,z,v,r,q)


if __name__=='__main__':unittest.main()
