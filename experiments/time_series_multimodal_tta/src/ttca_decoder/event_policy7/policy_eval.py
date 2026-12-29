"""Construct matched evidence ablations from the frozen action/evidence logs."""
from functools import lru_cache
from pathlib import Path
from time import monotonic
import numpy as np
from batch_decision import Engine
from study_config import RUN, SPEC, SEEDS, PRE, sha, read, save_npz, publish, utc
from check_base import METHODS, receipt
from trajectories import load
from preference import decisions
from effects import update
from learn_rules import features
from source_checks import SUPPLEMENT
from verify_sources import ARMS_VERIFIED
from corroborate import CONFIRMED
from revise_rules import conditions
from matched import auto_one,same_count,volume


# Paths 0/1/2 are variants following the same first call, 3 is broad, 4 is no call.
SEARCH=("automatic","first","raw_targeted","targeted","raw","blind","no_rule",
        "candidate_rule","revised","trained","first_update","broad_only","no_broad","no_entry_update","no_follow_update")
NUMERIC=METHODS+SUPPLEMENT+ARMS_VERIFIED+CONFIRMED
EXPOSED=tuple(k for k in SEARCH if k!="trained")
ARMS=NUMERIC+EXPOSED+("matched_auto","best_auto","main","chosen_base","serve","max_base","max_main")
PRIMARY=(("main","discovered"),("main","automatic"),("main","blind"),("main","raw"),
         ("main","no_rule"),("main","matched_auto"),("main","best_auto"),("discovered","control"))
EXTRA=(("main","history"),("main","semantic"),("main","chosen_base"),("main","max_main"),
       ("automatic","discovered"),("main","first"),("raw","discovered"),
       ("targeted","raw_targeted"),("targeted","automatic"),("targeted","discovered"),
       ("main","no_entry_update"),("main","no_follow_update"),("main","broad_only"),
       ("main","no_broad"),("candidate_rule","no_rule"),("revised","no_rule"),("discovered","semantic"),
       ("discovered","history"),("discovered","all"),("semantic","control"),("chosen_base","control"),
       ("max_main","max_base"),("serve","discovered"),("serve","main"),("verified","control"),
       ("verified_removed","control"),("verified_removed","verified"),("mask_fields","control"),
       ("mask_products","control"),("history","no_summary"),("confirmed","control"),("confirmed_removed","control"),
       ("confirmed","verified"),("confirmed","discovered"),("main","targeted"),("main","first_update"),("first_update","raw"))


def routes(entry,follow):
    return np.where(entry==1,follow,np.where(entry==2,3,4))


@lru_cache(None)
def documents():
    return read(RUN/"index/docs.json")


class Trial:
    def __init__(self,stage,t):
        self.stage=stage
        self.t=t
        with receipt(stage,t) as z:
            self.bg=dict(z)
        for kind,names in (("contrast",SUPPLEMENT),("verify",ARMS_VERIFIED),("agree",CONFIRMED)):
            supplemental=load(stage,t,kind)
            np.testing.assert_array_equal(self.bg["ids"],supplemental["ids"])
            self.bg.update({k:supplemental[k] for k in names})
        self.prior=self.bg["discovered"]
        self.paths=load(stage,t)
        self.state=load(stage,t,"states")
        self.branch=load(stage,t,"branches")
        self.heads=load("policy",t,"heads")
        self.early=load("policy",t,"early_heads")
        self.rule=read(RUN/"policy/rules"/(t+".json"))
        self.n=self.prior.shape[1]
        self.ids=self.bg["ids"]
        self.engine=Engine(self.bg["warm"],self.prior)
        self.action_cache={}
        for z in (self.paths,self.state,self.branch):
            np.testing.assert_array_equal(self.ids,z["ids"])
        np.testing.assert_allclose(self.branch["base"],self.prior.mean(0),atol=1.e-12)
        self.extra=np.zeros_like(self.prior[0])
        if self.rule["rule"]:
            x=features(self.branch,self.state,documents(),0)
            rule=self.rule["rule"]
            mask=np.array([rule["trigger"] in r for r in x])
            self.extra[mask]=rule["effects"]
        self.broad_extra=np.zeros_like(self.extra)
        if self.rule["rule"]:
            x=features(self.branch,self.state,documents(),3)
            self.broad_extra[np.array([rule["trigger"] in r for r in x])]=rule["effects"]
        self.enabled=self.rule["validation"]["approved"]
        self.revision=read(RUN/"policy/revision"/(t+".json"))["choice"]
        v=conditions(self.branch,self.state)[:,:,self.revision]
        self.ignored=np.column_stack([v,np.zeros(self.n,bool)])
        self.one=auto_one(t,self.branch,self.state,self.bg["times"])
        release=read(RUN/"policy/heads"/(t+".json"))["last_release"]
        assert int(self.bg["times"][0])>release

    def actions(self,gain):
        if gain in self.action_cache:
            return self.action_cache[gain]
        e0,f0=decisions(self.state,self.paths,self.heads,0)
        e,f=decisions(self.state,self.paths,self.heads,gain)
        eb,fb=decisions(self.state,self.paths,self.heads,gain,blind=True)
        np.testing.assert_array_equal(e,eb)
        a,b=decisions(self.state,self.paths,self.early,gain)
        active=routes(e,f)
        routes_by_arm=dict(automatic=np.full_like(e,3),first=np.zeros_like(e),
               raw_targeted=f0,targeted=f,raw=routes(e0,f0),blind=routes(e,fb),
               no_rule=active,candidate_rule=active,revised=active,trained=active,first_update=routes(a,b),
               broad_only=np.where(e==0,4,3),no_broad=np.where(e==0,4,f),
               no_entry_update=routes(e0,f),no_follow_update=routes(e,f0))
        assert tuple(routes_by_arm)==SEARCH
        self.action_cache[gain]=routes_by_arm
        return routes_by_arm

    def forecast(self,arm,reader,strength,gain):
        action=self.actions(gain)[arm]
        effects=self.branch[reader]
        x=np.concatenate([effects,np.zeros_like(effects[:,:1])],1)
        selected=x[np.arange(self.n)[None,:],action]
        if arm=="revised":
            selected[self.ignored[np.arange(self.n),action]]=0
        use_rule=arm=="candidate_rule" or (self.enabled and arm not in ("no_rule","revised"))
        if use_rule:
            selected=selected+(action<3)[...,None]*self.extra+(action==3)[...,None]*self.broad_extra
        return update(self.prior,strength*selected)

    def all(self,params):
        p={k:self.bg[k] for k in NUMERIC}
        for name in SEARCH:
            p[name]=self.forecast(name,**params["event"])
        a=self.actions(params["event"]["gain"])[params["route"]]
        matched=same_count(self.branch,self.one,params["event"]["reader"],a)
        if self.enabled:
            matched+=self.broad_extra*(volume(self.branch["slots"],a)>0)[...,None]
        p["matched_auto"]=update(self.prior,params["event"]["strength"]*matched)
        p["best_auto"]=self.forecast("automatic",**params["broad"])
        same=("discovered",)+SEARCH+("matched_auto","best_auto")
        raw=self.engine.decide(np.stack([p[name] for name in same]))
        act=dict(zip(same,raw,strict=True))
        for name in NUMERIC:
            if name!="discovered":
                act[name]=Engine(self.bg["warm"],p[name]).decide(p[name][None])[0]
        for name,key in (("main",params["route"]),("chosen_base",params["background"]),("serve",params["serve"])):
            p[name]=p[key]
            act[name]=act[key]
        for name,key in (("max_base","discovered"),("max_main","main")):
            p[name]=p[key]
            act[name]=p[name].argmax(-1)
        del p["trained"],act["trained"]
        assert tuple(p)==ARMS and set(act)==set(ARMS)
        self.engine.validate(p["main"],act["main"])
        # Shared prefix and body-only masking. No label-dependent branching.
        actions=self.actions(params["event"]["gain"])
        actions={**actions,"main":actions[params["route"]]}
        pos=np.stack([actions[x] for x in EXPOSED+("main",)])
        return dict(ids=self.ids,dates=self.bg["dates"],times=self.bg["times"],arms=ARMS,
                    p=np.stack([p[key] for key in ARMS]),pred=np.stack([act[key] for key in ARMS]),
                    action_arms=EXPOSED+("main",),actions=pos,seeds=SEEDS)


def export(stage,t,params):
    start=monotonic()
    dest=RUN/stage/"predictions"/(t+".npz")
    note=dest.with_suffix(".json")
    if note.exists():
        old=read(note)
        assert old["params"]==params and old["data"]==sha(dest)
        return sha(note)
    trial=Trial(stage,t)
    bank=trial.all(params)
    output=save_npz(dest,**bank)
    parents={f:sha(RUN/stage/f/(t+".json")) for f in ("background","contrast","verify","agree","ask","paths","states","branches")}
    parents.update({f:sha(RUN/"policy"/f/(t+".json")) for f in ("rules","heads")})
    print(stage,t,len(trial.ids),params["route"],"approved rule",trial.enabled,flush=True)
    return publish(note,dict(task=t,stage=stage,data=output,params=params,parents=parents,
                 lock=sha(RUN/"lock.json"),code=sha(Path(__file__)),n=len(trial.ids),utc=utc(),
                 seconds=monotonic()-start))
