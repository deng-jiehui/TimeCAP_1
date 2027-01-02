import unittest
from value_caseorders import (SUBJECT,TOPIC,POOL,SMART,NEWEST,HINT,SPECIFIC,FORCED,MEASURED,np,LABELS,
    FACT_ONLY,EARLY_REWARD,DEMAND,DAY_ONLY,FREE,MATCH,REFERENCE,INSPECT,identify,main,additional,schedule)
from value_family import pairs


class Pricing(unittest.TestCase):
    def test_contrasts(self):
        self.assertEqual(len(set(LABELS)),len(LABELS))
        self.assertEqual(len(pairs(main())),18)
        self.assertEqual(len(pairs(additional())),20)

    def test_stop(self):
        program=[identify(0,0),identify(0,1),identify(1,0),identify(0,1,[1,3,2])]
        options={k:[3]for k in POOL}
        options[SMART]=[0,1,2]
        paired={k:{'3':1}for k in (*FORCED,NEWEST,HINT,SPECIFIC)}
        frame=dict(program=program,options=options,paired=paired)
        raw=np.array([[1.,2.,3.,1.],[0.,0.,0.,1.],[0.,0.,2.,0.],[1.,0.,2.,1.]])
        basic=np.array([[2.,2.,-1.,0.]]*4)
        allow=np.array([True,True,True,False])
        external=np.array([1.,1.,1.,.2])
        d=schedule(frame,allow,raw,external,basic)
        np.testing.assert_equal(d[SUBJECT],[3,3,-1,-1])
        np.testing.assert_equal(d[DAY_ONLY],[2,0,-1,-1])
        np.testing.assert_equal(d[FREE],[2,-1,-1,-1])
        np.testing.assert_equal(d[MATCH],[1,1,-1,-1])
        np.testing.assert_equal(d[REFERENCE],[1,0,-1,-1])
        np.testing.assert_equal(d[DEMAND],[3]*4)
        np.testing.assert_equal(d[INSPECT],[3,3,3,-1])
        external[-1]=-1.
        u=schedule(frame,allow,raw,external,basic)
        self.assertTrue((u[SUBJECT]<0).all())
        np.testing.assert_equal(u[EARLY_REWARD],d[SUBJECT])
        self.assertTrue((u[DAY_ONLY]<0).all())


if __name__=='__main__':unittest.main()
