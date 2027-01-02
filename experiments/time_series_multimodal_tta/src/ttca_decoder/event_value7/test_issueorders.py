import unittest
import numpy as np
import value_issueorders as o
import value_issuereader as r
from value_family import pairs


class Prelookup(unittest.TestCase):
    def table(self):
        rows=[dict(arm=o.ISSUER,view=o.CURRENT,section=-1,rule='',ready=True),
              dict(arm=o.ASK,view=o.CURRENT,section=0,rule='',ready=True)]
        for x in o.ANALYSIS:
            for z in o.RULES:
                rows.append(dict(arm=x,view=o.CURRENT,section=0,rule=z,ready=x!=o.FACT))
        return rows

    def test_stop_free_but_missing_chargeable(self):
        rows=self.table()
        score=np.zeros((4,len(rows)))
        score[:3,0]=1.
        j=next(i for i,a in enumerate(rows)if a['arm']==o.MAIN)
        score[1,j]=1.
        score[2,j]=2.
        q=o.sell(rows,np.ones(4,bool),score,score)
        np.testing.assert_array_equal(q[o.PORTFOLIO],[0,0,j,-1])
        np.testing.assert_array_equal(q[o.MATCH],[0,0,0,-1])
        self.assertTrue((q[r.PRIVATE+o.MAIN]<0).all())
        self.assertTrue((q[r.PUBLIC+o.FACT]<0).all())
        np.testing.assert_array_equal(q[r.PUBLIC+o.MAIN],[j,j,j,-1])

    def test_empty_catalog_does_not_imply_a_search(self):
        x=np.zeros((3,0))
        assert pairs(r.effects())
        out=o.sell([],np.ones(3,bool),x,x)
        self.assertTrue(all((v==-1).all() for v in out.values()))

    def test_both_missing_preserve(self):
        p=np.array([[[.6,.4],[.7,.3]]])
        a=dict(asked=np.ones((1,2),bool),p=p,pred=p.argmax(-1))
        m=dict(view=['current','current'],multi=[False,False],doc=np.array([-1,0]),hit=np.array([False,True]))
        n=dict(m,doc=np.array([-1,-1]),hit=np.zeros(2,bool))
        d=r.check(a,a,m,n)
        self.assertEqual(d['only_a'],1)
        with self.assertRaises(AssertionError):r.check(a,dict(a,p=1.-p),m,n)

    def test_no_issuer_override_when_view_changes(self):
        rows=self.table()
        rows.append(dict(arm=o.NEWEST,view=o.CHANGE,section=2,rule='',ready=True))
        s=np.zeros((1,len(rows)));s[0,0]=1.
        x=o.baseline(rows,np.array([len(rows)-1]),s,s)
        self.assertEqual(int(x[0]),len(rows)-1)


if __name__=='__main__':unittest.main()
