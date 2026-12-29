"""Query learning only. Chronological windows from previous fitting data, no endpoint or reviewed labels."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/"event_change7"))
import early_base as parent
from early_base import (TASKS,SPEC,SEED,SEEDS,ROOT,read,publish,sha,digest,table,utc,save_npz,screen,clock,index,
             learning_labels,baseline,prefix,CLOCK,DAY,PLACES,stamp,dated,valid,card,surface,ArgumentParser,
             monotonic,Counter,defaultdict,patch,flock,LOCK_EX,LOCK_NB,WORKSPACE,permutation,vote,matrices)
from delta_config import receipt,split,time_indices,matrix as frozen_matrix
from density import Density
from cohort import CONFIG
from opening import context,Model,parse,LIMIT,REVISION,SYSTEM,hardware
from check_base import stats
from decision_credit import coefficients
from batch_decision import Engine
from functools import lru_cache
from hashlib import sha256
from datetime import datetime,timezone,timedelta
import json,re,numpy as np

RUN=ROOT/"timecap_event_evolve7_qwen35_9b_lora_r8_lr2e4_b2_tok48_s2022-26"
EXTERNAL=WORKSPACE.parent/"evolve_v1"
MARK=RUN/"base/complete.json"
PLAN=RUN/"protocol.json"
SEAL=RUN/"frozen/complete.json"
FINAL=RUN/"comparison/complete.json"
PERIODS=("first","second","practice","later")
EPOCHS=("first","second")
RAW_BASE=RUN/"base"
PRIOR=ROOT/"timecap_event_gap7_qwen35_9b_h64_b2_s2022-26"/"diagnosis/partitions.csv"
RANK=8
LR=2.e-4
BATCH=2


def length(t):
    # All of the earlier policy fitter, before its own development and review.
    a=split(t)[0]
    return (a+len(time_indices(t,"learn")))*8//10-a-1


def locations(t):
    h=len(index(t,"history"))
    k=length(t)
    assert h>3*k and len(index(t,"learn"))>k
    a=split(t)[0]
    groups=dict(warm=list(range(h-3*k,h-2*k-1)),first=list(range(h-2*k,h-k-1)),
                second=list(range(h-k,h-1)),practice=index(t,"learn")[:k-1],later=list(range(a,a+k)))
    assert [len(x) for x in groups.values()]==[k-1]*4+[k]
    assert len(set.union(*(set(x)for x in groups.values())))==5*k-4
    assert not set(index(t,"forward")).intersection(*[set.union(*(set(x) for x in groups.values()))])
    return groups


def phases(t,s):
    assert s in PERIODS
    return locations(t)[s]


def raw(t,s):
    """Never read a label after the end of the active training block."""
    assert s in EPOCHS
    ix=phases(t,s)
    return prefix(baseline.get_input(t),"train_y",max(ix)+1).reshape(-1)[ix].astype(int)


def histories(t):
    z=clock(t)
    count=len(index(t,"history"))
    # The first rows from the old fit prefix give a support set only.
    first=min(phases(t,"first"))
    # Very small health prefixes are not used to fit the reward. Text-only training can still use their reports.
    if first-1<=CONFIG.text_dim:return None
    def plan(_):return first-1,range(first,count),range(count+1,count+2)
    with patch.object(baseline,"parts",plan):
        d,ids,dates,end=baseline.inputs(t)
    assert len(d.y)==count and np.isfinite(d.target).all()
    np.testing.assert_array_equal(ids[:count],z["ids"][:count])
    return d


def one(t):
    z=clock(t)
    k=length(t)
    groups=locations(t)
    info=RAW_BASE/(t+".json")
    data=RAW_BASE/(t+".npz")
    if info.exists():
        assert read(info)["key"]==sha(data)
        return read(info)
    start=monotonic()
    inputs=histories(t)
    keys=("ids","dates","times","summary","end")
    rows={"fields":z["fields"],"seeds":SEEDS}
    old=frozen_matrix("policy",t,"background")
    assert old["arms"][0]=="semantic" and list(old["seeds"])==list(SEEDS)
    with receipt("policy",t) as parent_:
        upcoming={field:parent_[("reveal" if field=="end" else field)][:k] for field in keys}
    for a in ("ids","times","dates"):
        np.testing.assert_array_equal(upcoming[a],old[a][:k])
    upcoming["p"]=old["p"][0,:,:k].copy()
    # Hold the strong routine classifier fixed even if it has been fitted on a longer historical prefix.
    # Historical training inputs are never reloaded at this step.
    eng=Engine(old["warm"],upcoming["p"])
    off,slope=coefficients(eng,upcoming["p"])
    upcoming.update(off=off,slope=slope)
    assert np.ptp(upcoming["times"])>0
    past=-1
    for phase in PERIODS:
        ix=groups[phase]
        if phase=="later":part=upcoming
        else:
            part={key:z[key][ix] for key in keys}
            if phase=="practice":
                part.update({key:z[key][:,ix]for key in ("p","off","slope")})
            elif inputs is None:
                # Only unlabeled news retrieval is possible here. Never supply an invented probability.
                part["p"]=np.empty((0,len(ix),len(SPEC[t]["classes"])))
            else:
                m=ix[0]-1
                assert inputs.cutoff[ix[0]]>z["end"][m-1]
                p=np.stack([Density(inputs,m,seed,CONFIG).posterior(np.array(ix),(0,1))for seed in SEEDS])
                part["p"]=p
        assert np.all(np.diff(part["times"])>0) and np.all(part["end"]>part["times"])
        assert past<part["times"][0]
        past=part["end"][-1]
        if part["p"].size:
            assert np.isfinite(part["p"]).all() and (part["p"]>0).all()
            np.testing.assert_allclose(part["p"].sum(-1),1.,atol=1.e-8)
        for tag,a_ in part.items():rows[phase+"_"+tag]=a_
    h=save_npz(data,**rows)
    publish(info,dict(key=h,task=t,utc=utc(),groups=groups,history_count=count_of(t),
                  regular_fields=list(z["fields"]),duration=monotonic()-start,seeds=SEEDS))
    return read(info)


def count_of(t):return len(index(t,"history"))


@lru_cache(maxsize=None)
def data(t,s):
    assert t in TASKS and s in PERIODS
    p=RAW_BASE/(t+".npz")
    assert read(p.with_suffix(".json"))["key"]==sha(p)
    with np.load(p,allow_pickle=False) as f:
        v={k[len(s)+1:]:f[k]for k in f.files if k.startswith(s+"_")}
        v.update(fields=f["fields"])
    assert len(v["ids"])==len(phases(t,s))
    return v


def check():
    v=read(MARK)
    assert v["creator"]==sha(Path(__file__)) and v["earlier"]==sha(parent.PREFLIGHT)
    assert v["allocation"]==sha(PRIOR) and v["verified"]==sha(RAW_BASE/"preflight.csv")
    for t,h in v["files"].items():
        p=RAW_BASE/(t+".json")
        assert sha(p)==h and read(p)["key"]==sha(p.with_suffix(".npz"))
    return v


def setup():
    if MARK.exists():return check()
    import csv
    started=monotonic()
    earlier=screen()
    assert not PLAN.exists()
    declared={row["task"]:int(row["nested_fit"])for row in csv.DictReader(PRIOR.open())}
    assert declared=={t:length(t)for t in TASKS} and sum(declared.values())==114
    RAW_BASE.mkdir(exist_ok=True,parents=True)
    dest={}
    inspection=[]
    qualified=[]
    for t in TASKS:
        summary=one(t)
        print(t,summary["regular_fields"],flush=True)
        dest[t]=sha(RAW_BASE/(t+".json"))
        z=data(t,"practice")
        y=learning_labels(t)[:length(t)-1]
        pred=vote(z["p"].argmax(-1),z["p"].shape[-1])
        k=len(SPEC[t]["classes"])
        f,kappa,ba,acc=matrices(y,pred[None],k,np.ones((1,len(y))))[0,0]
        info=permutation(y,pred,k)
        yes=t in earlier["both"] and kappa>0 and info["permutation_p"]<.05
        if yes:qualified.append(t)
        inspection.append(dict(task=t,n=len(y),macro_f1=f,kappa=kappa,balanced_accuracy=ba,accuracy=acc,
               **info,earlier_qualified=t in earlier["both"],qualified=bool(yes)))
    h=table(RAW_BASE/"preflight.csv",inspection)
    publish(MARK,dict(creator=sha(Path(__file__)),earlier=sha(parent.PREFLIGHT),allocation=sha(PRIOR),
        files=dest,qualified=qualified,verified=h,utc=utc(),seed=SEED,seeds=SEEDS,
        slots={s:sum(len(locations(t)[s])for t in TASKS) for s in locations(TASKS[0])},
        scope="60/20/20 before gaps on retained training-only positions. Earlier context permitted. "
          "Newspaper retrieval self-supervision is independent of target labels. No evaluation targets or test.",
        seconds=monotonic()-started))
    return check()


if __name__=="__main__":
    print(setup()["qualified"])
    print((RAW_BASE/"preflight.csv").read_text())
