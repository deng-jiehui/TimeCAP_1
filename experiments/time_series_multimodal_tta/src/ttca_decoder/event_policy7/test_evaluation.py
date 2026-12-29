"""End-to-end smoke tests on deterministic mathematical fixtures only."""
import unittest
from unittest.mock import patch
import numpy as np
from study_config import SPEC,SEEDS
from policy_eval import Trial,Engine,ARMS,NUMERIC,PRIMARY,EXTRA
from effects import branches,update
from preference import decisions
from matched import volume,same_count
from score_locked import evaluate
from tune_policy import rank,CANDIDATES,BASES,available_tasks


def instance(k,n):
    g=np.random.default_rng(2026)
    a=Trial.__new__(Trial)
    a.n=n
    a.ids=np.arange(n)
    a.bg={name:g.dirichlet(np.ones(k),size=(3,n)) for name in NUMERIC}
    a.bg.update(times=np.arange(n),dates=np.arange(n),warm=g.dirichlet(np.ones(k),size=64))
    a.prior=a.bg["discovered"]
    a.engine=Engine(a.bg["warm"],a.prior)
    a.action_cache={}
    size=g.integers(0,3,size=n)
    ids=g.integers(0,500,size=(n,5))
    ids[size==0]=-1
    ids[size==1]=np.where([True,False,False,True,False],ids[size==1],-1)
    a.paths={"slots":ids,"count":size}
    a.branch={"base":a.prior.mean(0),"slots":ids}
    a.one={}
    for name in ("joint","direct","local"):
        raw=g.normal(size=(n,5,k))
        raw[ids<0]=0
        a.one[name]=raw[:,3]
        a.branch[name]=branches(raw,ids)
    a.state={"reference":g.normal(size=(3,n,3)),"hidden":g.normal(size=(3,n,6)),"eligible":size>0}
    a.heads={}
    for key in ("next","entry"):
        for seed in SEEDS:
            stem=f"{key}_{seed}_"
            for name,v in dict(u=g.normal(size=(7,4)),v=g.normal(size=(4,3)),
                              loc=np.zeros(6),scale=np.ones(6)).items():
                a.heads[stem+name]=v
    a.early=a.heads.copy()
    a.ignored=np.zeros((n,5),bool)
    a.enabled=True
    a.extra=g.normal(size=(n,k))*(size>0)[:,None]
    a.broad_extra=a.extra.copy()
    return a


class EndToEnd(unittest.TestCase):
    def test_predictions(self):
        for k in (2,3):
            a=instance(k,67)
            hyper=dict(reader="joint",strength=.5,gain=.25)
            z=a.all(dict(event=hyper,broad=hyper,route="trained",background="control",serve="main"))
            self.assertEqual(len(ARMS),len(set(ARMS)))
            self.assertEqual(len(set(PRIMARY+EXTRA)),len(PRIMARY+EXTRA))
            self.assertEqual(z["p"].shape,(len(ARMS),3,67,k))
            self.assertTrue(all(s in ARMS for pair in PRIMARY+EXTRA for s in pair))
            np.testing.assert_allclose(z["p"].sum(-1),1,atol=1.e-12)
            for key in ("main","automatic","matched_auto","first_update"):
                np.testing.assert_array_equal(z["p"][ARMS.index(key)][:,a.paths["count"]==0],
                                              a.prior[:,a.paths["count"]==0])
            self.assertTrue((volume(a.paths["slots"],a.actions(.25)["trained"])<=2).all())
    def test_ranking_isolation(self):
        r=[]
        for t in ("allowed","excluded"):
            for i,a in enumerate([d["arm"] for d in CANDIDATES]+list(BASES)):
                r.append(dict(task=t,arm=a,index=i,f1=i/100,auroc=.5,score=i/100+.5))
        expect=rank(r,["allowed"])[0]
        for x in r:
            if x["task"]=="excluded":
                x["score"]=-1.e6
        self.assertEqual(expect,rank(r,["allowed"])[0])
    def test_no_historical_access(self):
        with patch("score_locked.RUN") as mock:
            mock.__truediv__.return_value.__truediv__.return_value.exists.return_value=False
            mock.__truediv__.return_value.__truediv__.return_value.__truediv__.return_value.exists.return_value=False
            with self.assertRaises(PermissionError):
                evaluate("paper")

if __name__=="__main__":
    unittest.main()
