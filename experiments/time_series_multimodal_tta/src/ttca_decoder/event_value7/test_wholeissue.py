import unittest
import numpy as np
import value_wholeissue as issue


def parts(lo,hi,data):
    n=len(lo)
    a=dict(slots=np.arange(n),start=np.array(lo),stop=np.array(hi),pos=np.zeros(n),
        group=np.full(n,'r'),style=np.full(n,issue.TEXT),time=np.full(n,5),old=np.full(n,3),
        changed=np.zeros(n,bool),obs=np.stack([data,data],axis=1))
    cards=[dict(issuer='v',source='r',style=issue.TEXT,time=5,old=3,heading='a')for _ in lo]
    return a,cards,0,list(range(n))


class WholeIssue(unittest.TestCase):
    def test_same_claim_partition_invariance(self):
        a=issue.full_record(*parts([0.],[1.],[[.3,.2]]))
        b=issue.full_record(*parts([0.,.25],[.25,1.],[[.3,.2],[.3,.2]]))
        np.testing.assert_allclose(a['obs'],b['obs'])
        self.assertEqual(a['span'],b['span'])

    def test_peak_and_weighted_mean(self):
        a=issue.full_record(*parts([0.,.25],[.25,1.],[[.1,.9],[.8,.2]]))
        np.testing.assert_allclose(a['obs'][0],[.8,.9,.625,.375])

    def test_missing_interval_not_silently_imputed(self):
        a=issue.full_record(*parts([0.,.75],[.25,1.],[[.1,.9],[.8,.2]]))
        self.assertEqual(a['span'],.5)
        np.testing.assert_allclose(a['obs'][0],[.8,.9,.45,.55])

    def test_no_collision(self):
        with self.assertRaises(AssertionError):
            issue.full_record(*parts([0.,.25],[.5,1.],[[.1,.9],[.8,.2]]))
        a=parts([0.,.5],[.5,1.],[[.1,.9],[.8,.2]])
        a[0]['time'][1]+=1
        with self.assertRaises(AssertionError):issue.full_record(*a)

    def test_contract_only_exposes_settlement(self):
        p=dict(left=dict(settle=10.,volume=123.),right=dict(settle=20.,volume=100.),first=8,last=9,
               old=1,time=2,contract='example')
        x=issue.exchange_record(p,0)
        self.assertEqual(x['obs'].shape,(2,1))
        self.assertTrue(x['changed'])
        np.testing.assert_allclose(x['obs'].ravel(),np.log([10.,20.]))

    def test_same_issue_no_change(self):
        d=dict(c=np.ones((2,1)),clock=np.ones((2,1)),valid=np.array([True,False]),
                observed=np.array([[[.1],[.1]],[[.5],[.6]]]))
        q,x,ok=issue.design_(d,issue.CHANGE)
        self.assertFalse(ok.any())
        self.assertTrue(issue.design_(d,issue.CURRENT)[2].all())


if __name__=='__main__':unittest.main()
