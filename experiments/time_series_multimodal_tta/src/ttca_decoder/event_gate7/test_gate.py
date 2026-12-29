"""Deterministic, label-free prechecks and optional post-freeze integrity checks."""
from unittest import TestCase,main
import numpy as np
from gate_io import TASKS,AUDIT,FREEZE,LEARN,CHECK,SEED,inside,read
from evidence_bound import apply,ACCEPTED,CONTRADICTED,UNRELATED,ABSENT,AMBIGUOUS
from replay import ARMS,NEW
from evaluate import boot,summarize,check_bank
from collections import defaultdict


class EvidenceTests(TestCase):
    def test_reader_api(self):
        from types import SimpleNamespace
        from response_model import reading
        rng=np.random.default_rng(SEED)
        for k in (2,3):
            c=SimpleNamespace(e=rng.normal(size=(11,4,k)),x=rng.normal(size=(11,4,7)),
                    age=np.ones((11,4)),doc=np.ones((11,4)))
            p=rng.dirichlet(np.ones(k),size=11)
            par=dict(loc=rng.normal(size=7),memory=rng.normal(size=(7,k)),rate=p.mean(0))
            a=reading(c,p,dict(**par,trust=np.zeros(5)),"residual")
            b=reading(c,p,dict(**par,trust=rng.normal(size=5)),"residual")
            np.testing.assert_array_equal(a,b)

    def test_no_support_is_exact_identity(self):
        p=np.array([[.4,.6]]*4)
        l=np.array([[0,0,0,8],[0,0,8,0],[0,0,0,0],[0,8,0,0]])[:,None,:]
        age=np.array([[1.],[1.],[1.],[np.inf]])
        legacy=np.tile([[[1.,-1.]]],(4,1,1))
        q,r=apply(p,l,age,legacy)
        np.testing.assert_array_equal(q,p)
        np.testing.assert_array_equal(r["reason"].ravel(),[UNRELATED,AMBIGUOUS,AMBIGUOUS,ABSENT])

    def test_direction_and_age(self):
        old=np.array([[.8,.2]]*4)
        x=np.tile([[[0.,10.,0.,0.]]],(4,1,1))
        e=np.tile([[[-4.,4.]]],(4,1,1))
        e[2]*=-1
        e[3]=0.
        q,r=apply(old,x,np.array([[1.],[96.],[1.],[12.]]),e)
        self.assertGreater(q[0,1],q[1,1])
        self.assertGreater(q[1,1],old[1,1])
        np.testing.assert_array_equal(q[2:],old[2:])
        np.testing.assert_array_equal(r["reason"].ravel(),[ACCEPTED,ACCEPTED,CONTRADICTED,CONTRADICTED])

    def test_weak_confidence(self):
        x=np.tile([[[0.,4.,0.,0.]]],(2,1,1))
        x[0,0,3]=3.99
        old=np.array([[.4,.6]]*2)
        q,r=apply(old,x,np.ones((2,1)),np.tile([[[-1.,1.]]],(2,1,1)))
        self.assertLess(q[0,1],q[1,1])
        self.assertLess(r["strength"][0,0],r["strength"][1,0])

    def test_tails_rejection_and_duplicate(self):
        p=np.array([[.2,.4,.4]])
        l=np.array([[[0.,0.,3.,0.],[0.,0.,0.,5.]]])
        m=np.array([[[1.,-1.,1.],[700.,1.,0.]]])
        age=np.ones((1,2))
        q,r=apply(p,l,age,m)
        self.assertLess(q[0,1],p[0,1])
        self.assertAlmostEqual(q[0,0]/q[0,2],.5)
        np.testing.assert_array_equal(q,apply(p,l[:,:1],age[:,:1],m[:,:1])[0])
        l[:,1]=l[:,0]
        m[:,1]=m[:,0]
        np.testing.assert_array_equal(q,apply(p,l,age,m)[0])
        for bad in (0.,-1.,337.):
            with self.assertRaises(AssertionError):
                apply(p,l,age*bad,m)

    def test_random_bound_and_permutation(self):
        rng=np.random.default_rng(SEED)
        for k in (2,3):
            p=rng.dirichlet(np.ones(k),size=1500)
            logits=rng.normal(size=(len(p),2,4))
            age=rng.uniform(.001,336.,size=(len(p),2))
            old=rng.normal(size=(len(p),2,k))*5.
            q,r=apply(p,logits,age,old)
            np.testing.assert_array_equal(q,apply(p,logits[:,::-1],age[:,::-1],old[:,::-1])[0])
            self.assertLessEqual(np.ptp(np.log(q/p),axis=-1).max(),1.+1e-10)

    def test_calendars(self):
        self.assertEqual(sum(len(inside(t,CHECK)) for t in TASKS),643)
        self.assertEqual(sum(len(inside(t,LEARN)) for t in TASKS),631)
        for t in TASKS:
            self.assertEqual(inside(t,CHECK)[0]-inside(t,LEARN)[-1],2)
        self.assertEqual(read(AUDIT)["sums"]["n"],1067)

    def test_all_metrics_without_real_labels(self):
        rng=np.random.default_rng(SEED)
        for k in (2,3):
            p=rng.dirichlet(np.ones(k),size=(len(ARMS),3,40))
            v=p.argmax(-1)
            weights=rng.multinomial(40,np.ones(40)/40,size=75)
            weights[0]=1
            for y in (np.arange(40)%k,np.zeros(40,int)):
                x=boot(dict(p=p,pred=v),y,weights)
                a=defaultdict(list)
                summarize(a,"fake",8,x.mean(axis=2),x[0],v[:,0]==y)
                self.assertEqual(len(a["metrics"]),len(ARMS))
                if len(set(y))==1:
                    self.assertIsNone(a["metrics"][0]["auroc"])

    def test_pinned_replay_if_present(self):
        if not FREEZE.exists():
            self.skipTest("predictions not yet issued")
        _,bank=check_bank()
        for t,z in bank.items():
            for j,name in enumerate(NEW):
                inactive=np.all(z["delta"][j]==0.,axis=-1)
                k=ARMS.index(name)
                i=ARMS.index("base")
                np.testing.assert_array_equal(z["p"][k][inactive],z["p"][i][inactive])
                np.testing.assert_array_equal(z["pred"][k][inactive],z["pred"][i][inactive])
                np.testing.assert_array_equal(z["columns"][j]>=0,z["reason"][j]!=ABSENT)


if __name__=="__main__":
    main(verbosity=2)
