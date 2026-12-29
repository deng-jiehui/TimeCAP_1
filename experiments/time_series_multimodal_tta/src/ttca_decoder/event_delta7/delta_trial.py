"""Training-only fits and deterministic interventions on the same origins."""
from functools import lru_cache
from pathlib import Path
from time import monotonic
import numpy as np
from delta_config import (HOME,OUT,PLAN,HISTORY,SEEDS,TASKS,sha,read,check,checkpoint,matrix,
                         time_indices,seal,old,digest)
from delta_protocol import DESIGN
from prior_adjust import support,adjusted,confirmed,ADJUST
from select_base import verified
from response_model import Cases,fit,actions,reading,posterior,READERS
from batch_decision import Engine
from effects import training

FIELDS=("logistic","residual","kernel")
FOLDERS={"learn":"inner_heads","all":"final_heads"}
BASE=("base","semantic","history","routine_control","history_only","previous_main")
PATHS=("agent","automatic","first","masked","matched_auto","same_first_auto","proposal",
       "no_entry","no_follow","open","open_mask","fresh","direct","counter","broad_once",
       "no_response_fit","no_learning","rule","rule_removed","best_auto","best_raw","serve")
ARMS=BASE+PATHS
PRIMARY=(("agent","base"),("agent","automatic"),("agent","masked"),("agent","timecap_9b"))
EXTRA=(("agent","first"),("agent","matched_auto"),("agent","same_first_auto"),
       ("agent","proposal"),("agent","no_entry"),("agent","no_follow"),("agent","no_learning"),
       ("agent","no_response_fit"),("agent","best_auto"),("agent","best_raw"),("agent","open"),
       ("agent","previous_main"),("agent","semantic"),("agent","history"),("agent","routine_control"),
       ("rule","rule_removed"),("open","open_mask"),("automatic","base"),("first","base"),
       ("proposal","base"),("base","semantic"),("semantic","history"),("semantic","routine_control"),
       ("base","timecap_9b"),("agent","timecap_half"),("serve","timecap_9b"),("serve","base"),
       ("agent","bert"),("agent","five_examples"),("base","history_only"),("agent","history_only"),
       ("agent","direct"),("agent","fresh"),("agent","counter"),("agent","broad_once"))


def train(t,part):
    path,done=checkpoint("policy",t,FOLDERS[part])
    if done:
        assert read(path.with_suffix(".json"))["code"]==sha(Path(__file__))
        assert read(path.with_suffix(".json"))["core"]==sha(HOME/"response_model.py")
        return
    start=monotonic()
    ix=time_indices(t,part)
    c=Cases("policy",t,ix)
    m=support(t,part)
    np.testing.assert_array_equal(c.p,m["history"])
    fitted=[fit(c,m["labels"],s) for s in range(len(SEEDS))]
    arrays={k:np.stack([r[k] for r in fitted]) for k in fitted[0]}
    # All outcomes here belong to the declared support. No target-label file is a fit input.
    assert all(np.isfinite(v).all() for v in arrays.values())
    inputs={n:sha(OUT/"policy"/n/(t+".json")) for n in ("controlled","impact","rules","background")}
    seal(path,"policy",t,dict(ids=c.ids,seeds=SEEDS,**arrays,**m),__file__,parents=inputs,
         core=sha(HOME/"response_model.py"),design=sha(DESIGN),part=part,
         params=dict(shrink=.25,memory_ridge=4,preference_ridge=4,entry=.08,second=.15),
         seconds=monotonic()-start)


class Trial:
    def __init__(self,t,stage,name):
        self.task=t
        self.stage=stage
        inner=stage=="policy"
        part="learn" if inner else "all"
        index=time_indices(t,"check") if inner else slice(None)
        m=matrix("policy",t,FOLDERS[part])
        assert tuple(m["seeds"])==SEEDS
        self.params=[{k:v[s] for k,v in m.items() if k not in ("ids","seeds","history","labels","beta")}
                     for s in range(3)]
        c=self.c=Cases(stage,t,index)
        assert not set(m["ids"]).intersection(c.ids)
        b=matrix(stage,t,"background")
        self.times=b["times"][index]
        self.dates=b["dates"][index]
        warm=m["history"].mean(0)[-64:] if inner else b["warm"]
        self.p,self.warm=adjusted(c.p,warm,m,name)
        self.engine=Engine(self.warm,self.p)
        self.routes={}
        self.effects={}
        for s,param in enumerate(self.params):
            for mode in ("learned","proposal","open","no_entry","no_follow"):
                for hide in (False,True):
                    a=actions(c,c.p[s],param,mode,hide)
                    self.routes[mode,hide,s]=a
            for reader in READERS:
                self.effects[reader,s]=reading(c,self.p[s],param,reader)

    def columns(self,mode,s):
        c=self.c
        if mode in ("agent","rule","rule_removed","no_response_fit"):
            mode="learned"
        if mode=="automatic":
            return c.pair(3,4)
        if mode in ("direct","counter","fresh","broad_once"):
            return c.pair({"direct":6,"counter":7,"fresh":8,"broad_once":3}[mode])
        if mode in ("first","matched_auto","same_first_auto"):
            a=self.routes["learned",False,s]
            if mode=="first":
                return c.pair(a[:,0])
            if mode=="matched_auto":
                return c.pair(np.where(a[:,0]>=0,3,-1),np.where(a[:,1]>=0,4,-1))
            # Only a regular first read has a possible second state.
            assert np.all((a[:,1]<0)|(a[:,0]==0))
            return c.pair(a[:,0],np.where(a[:,1]>=0,5,-1))
        if mode=="no_learning":
            mode="proposal"
        if mode=="masked":
            return self.routes["learned",True,s]
        if mode=="open_mask":
            return self.routes["open",True,s]
        return self.routes[mode,False,s]

    def issue(self,mode,reader,strength,rule=False):
        if mode=="base":
            return self.p.copy(),np.full((3,self.c.n,2),-1,int)
        columns=np.stack([self.columns(mode,s) for s in range(3)])
        e="literal" if mode in ("no_response_fit","no_learning") else reader
        program=self.c.rule if rule else 0
        v=np.stack([posterior(self.c,self.p[s],a,self.effects[e,s],strength,program)
                    for s,a in enumerate(columns)])
        return v,columns

    def fixed(self,settings):
        """All interventions use the same reader, strength and history except explicit ablations."""
        c=self.c
        main=settings["agent"]
        results={}
        cols={}
        for arm in PATHS:
            opt=main
            if arm in ("serve","best_auto","best_raw"):
                opt=settings[arm]
                mode=opt["mode"]
            else:
                mode=arm
            results[arm],cols[arm]=self.issue(mode,opt["reader"],opt["strength"],arm=="rule")
        results["base"]=self.p
        act=self.engine.decide(np.stack([results[k] for k in ("base",*PATHS)]))
        pred=dict(zip(("base",*PATHS),act,strict=True))
        for arm in ("same_first_auto","matched_auto"):
            np.testing.assert_array_equal(cols[arm]>=0,cols["agent"]>=0)
        for arm in ("first","same_first_auto","masked"):
            np.testing.assert_array_equal(cols[arm][:,:,0],cols["agent"][:,:,0])
        np.testing.assert_array_equal(results["agent"],results["rule_removed"])
        a=old(self.stage,self.task,"predictions")
        np.testing.assert_array_equal(a["ids"],c.ids)
        np.testing.assert_array_equal(a["seeds"],SEEDS)
        for tag,source in (("semantic","semantic"),("history","history"),("routine_control","control"),
                           ("history_only","no_summary"),("previous_main","main")):
            j=list(a["arms"]).index(source)
            pred[tag]=a["pred"][j]
            results[tag]=a["p"][j]
        np.testing.assert_array_equal(results["semantic"],c.p)
        return dict(ids=c.ids,times=self.times,dates=self.dates,seeds=SEEDS,arms=ARMS,
                    p=np.stack([results[j] for j in ARMS]),pred=np.stack([pred[j] for j in ARMS]),
                    plans=PATHS,columns=np.stack([cols[k] for k in PATHS]))
