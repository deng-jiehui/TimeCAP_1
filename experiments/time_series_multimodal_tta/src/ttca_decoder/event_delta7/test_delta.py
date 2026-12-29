"""CPU-only contract tests. Outcome-free fixtures, including the public summary renderer."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
from unittest.mock import patch
import numpy as np
from delta_config import OUT,TASKS,SEEDS,time_indices,matrix,read,LOCK,check
from lock_delta import verify,METHODS,PAIRS
from delta_trial import Trial
from issue_delta import verify_arrays
from response_model import actions
from decision_credit import coefficients
from batch_decision import Engine
from impact import gate,signal,combine
from assess_train import diagnostics,ALL,results
from score_locked import panels
import budgeted_search as bs
import render_review as report
import timecap_votes as comparator


class Tests(unittest.TestCase):
    def test_split_and_registry(self):
        conf=verify()
        self.assertEqual((len(METHODS),len(ALL)),(79,84))
        self.assertEqual(len(set(PAIRS)),len(PAIRS))
        for a,b,_ in report.PAIRS:
            self.assertIn((a,b),PAIRS)
        for name,total in (("learn",631),("gap",7),("check",643)):
            self.assertEqual(sum(len(time_indices(t,name)) for t in TASKS),total)
        d=check()["stages"]
        for t in TASKS:
            self.assertTrue(conf["plans"][t]["mature"]<min(d[s][t]["first"] for s in ("cal","paper")))

    def test_direct_effects(self):
        e=signal(np.zeros((5,2,4)),np.full((5,2),np.inf),3)
        self.assertTrue((e==0).all())
        p=np.full((5,3),1./3)
        mask=gate(1,e,np.full((5,2),np.inf),p)
        self.assertFalse(mask.any())
        self.assertFalse(combine(e,mask).any())

    def test_affine_representation(self):
        rng=np.random.default_rng(2026)
        for k in (2,3):
            for h in (9,64):
                warm=rng.dirichlet(np.ones(k),size=h)
                p=rng.dirichlet(np.ones(k),size=(3,85))
                eng=Engine(warm,p)
                b,v=coefficients(eng,p)
                np.testing.assert_array_equal((b+v*p).argmax(-1),eng.decide(p[None])[0])

    def test_no_peeking(self):
        t="weather_hs"
        trial=Trial(t,"policy","local")
        c=trial.c
        m=matrix("policy",t,bs.BANK["learn"])
        initial=bs.decide(c,0,m)
        mask=bs.decide(c,0,m,True)
        prior=actions(c,c.p[0],trial.params[0])
        c.e[:,1:]=1.e4
        c.age[:,1:]=0.
        c.x[:,1:]*=-1.
        np.testing.assert_array_equal(prior,actions(c,c.p[0],trial.params[0]))
        np.testing.assert_array_equal(initial,bs.decide(c,0,m))
        c.h[1]*=-1.
        c.e[:,0]=1.e3
        c.q[1]=0.
        np.testing.assert_array_equal(mask,bs.decide(c,0,m,True))

    def test_archive_and_allocation(self):
        if not all((OUT/"cal/predictions"/(t+".json")).exists() for t in TASKS):
            self.skipTest("Run after issuing the unlabelled calibration predictions")
        for t in TASKS:
            z=matrix("cal",t,"predictions")
            verify_arrays(t,z,"cal")
            for a,b in (("agent","matched_auto"),("credit","credit_equal"),("budget","budget_equal"),
                        ("budget_autostop","stop_equal"),("replace","same_lead"),("surprise","surprise_equal")):
                j,k=map(list(z["plans"]).index,(a,b))
                np.testing.assert_array_equal(z["columns"][j]>=0,z["columns"][k]>=0)
            # Guarantee that archived input dates are checked even when two consecutive deadlines agree.
            z["times"][1]=z["times"][0]-1
            with self.assertRaises(AssertionError):
                verify_arrays(t,z,"cal")

    def test_reference_shape(self):
        class Fake:
            model=SimpleNamespace(device=None)
            def encode(self,label,prompts,keep):
                assert all("Outcome #5" in q[1] for q in prompts[-3:])
                return None,np.zeros((len(prompts),4)),dict(distinct=len(set(prompts)))
        # No model is loaded. Verify prompt construction against available train-only encoder references.
        for t in ("weather_hs","finance_sp500"):
            if not (OUT/"cal/encoder"/(t+".json")).exists() or (OUT/"cal/timecap"/(t+".json")).exists():
                continue
            with patch.object(comparator,"seal") as sink:
                comparator.predict(t,Fake())
                a=sink.call_args.args[3]
                self.assertEqual(a["p"].shape[:3],(5,3,len(a["ids"])))

    def test_render_fixture(self):
        # Artificial labels and artificial probabilities; no historical outcomes are accessed here.
        rng=np.random.default_rng(2026)
        data=defaultdict(list)
        bank={}
        truth={}
        for i,t in enumerate(TASKS):
            k=3 if i in (3,4) else 2
            z=rng.dirichlet(np.ones(k),size=(len(ALL),3,36))
            days=[f"2001-{1+j//27:02d}-{1+j%27:02d}" for j in range(36)]
            bank[t]=dict(pred=z.argmax(-1),p=z,dates=np.array(days))
            truth[t]=np.arange(36)%k
        for p in panels(bank,truth,8,80):
            results(p,data,8)
        data["cal_actions"]=[]
        data["paper_actions"]=[]
        for group in ("cal","paper"):
            data[group+"_changes"]=[]
            data[group+"_coverage"]=[]
        text=report.render(data,["surprise_auto"],"fixture")
        self.assertIn("原论文目标无评分",text)
        self.assertIn("同 9B 的 TimeCAP",text)
        self.assertEqual(len(data["metrics"]),len(ALL)*8)


if __name__=="__main__":
    unittest.main(verbosity=2)
