import unittest
from value_publicationtrial import *
from value_family import pairs
from value_publicationfactor import ORDER


class CheckPairedSystem(unittest.TestCase):
    def test_contrasts(self):
        for names in (primary(),secondary()):
            for a,b in pairs(names):
                for k in [a,b]:self.assertIn(k,(*LABELS,PRIMARY,PRIOR))
        self.assertEqual(len(LABELS),len(set(LABELS)))
        self.assertEqual(ORDER[-1],NO_PROOF)

    def test_keep_receiving_coefficients(self):
        source=np.array([1,-1,1])
        host=np.array([2,-1,0])
        g=dict(x=np.arange(18).reshape(3,3,2),a=np.arange(6).reshape(3,2))
        q,d,a=stage(g,source,PIN+PEER,host)
        np.testing.assert_equal(q,host)
        np.testing.assert_equal(a,g['a'])
        np.testing.assert_equal(d['x'][0,2],g['x'][0,1])
        np.testing.assert_equal(d['x'][2,0],g['x'][2,1])
        np.testing.assert_equal(d['x'][1],g['x'][1])

    def test_full_coverage_and_abstention(self):
        c=dict(options={k:[0]for k in MENU},match={k:{'0':1}for k in PAIRS})
        c['options'][LEARNED]=[1]
        permitted=np.array([True,False,True])
        scores={v:np.array([[1.,0.],[2.,3.],[0.,0.]])for v in (*VIEWS,'full')}
        result_=order(c,permitted,scores,np.ones(2,bool),np.zeros((3,2)))
        np.testing.assert_equal(result_[BOTH],[0,-1,-1])
        np.testing.assert_equal(result_[SAME_DAY],[1,-1,-1])
        np.testing.assert_equal(result_[UNIVERSAL],[1,1,1])
        np.testing.assert_equal(result_[FREEDOM],[-1]*3)
        result_=order(c,permitted,scores,np.zeros(2,bool),np.zeros((3,2)))
        np.testing.assert_equal(result_[BOTH],[-1]*3)
        np.testing.assert_equal(result_[MANDATORY],[0]*3)

    def test_no_use_when_no_valid_proposal(self):
        c=dict(options={k:[]for k in MENU},match={k:{}for k in PAIRS})
        c['options'][LEARNED]=[1]
        empty=np.ones((3,2))
        scores={v:empty for v in (*VIEWS,'full')}
        choices=order(c,np.ones(3,bool),scores,np.ones(2,bool),empty)
        for k in (BOTH,MANDATORY,UNIVERSAL,AVAILABLE,TITLE):np.testing.assert_equal(choices[k],[-1]*3)


if __name__=='__main__':unittest.main()
