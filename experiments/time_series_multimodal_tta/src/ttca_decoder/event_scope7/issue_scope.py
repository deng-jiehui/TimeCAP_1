"""Predeclare, freeze the search material once, then compare readers on identical material."""
from argparse import ArgumentParser
from time import monotonic
import numpy as np

from scope_io import (HERE, TASKS, SEEDS, SEED, HISTORY, PRIOR, PRE, AUDIT, LOCK, MATERIAL, FREEZE, OUT,
                      parents, docs, verify_files, read, utc, publish, sha, digest, csvrows)
from scope_preflight import describe, parts, truth, common
from archive_facts import areas, extract
from scope_check import Request, reason, scoped, REASON, NO_DOC, OBSERVED, MATCHED, UNSPECIFIED
from evidence_bound import apply, ACCEPTED
from delta_config import matrix, receipt, save_npz
from response_model import Cases, fit, effects, library_vectors, reading
from decision_credit import coefficients, train_one, conservative_effect, PARAMS
from replay import routes, PLANS
from batch_decision import Engine
from conditional_news import ordinary, raw
from effects import update

FILES = ("issue_scope.py","scope_io.py","scope_preflight.py","archive_facts.py","scope_check.py",
         "test_scope.py","audit_scope.py","score_scope.py","run.sh","requirements.txt")
ACTIONS = tuple(PLANS)
BEFORE = tuple("bounded_"+name for name in ACTIONS)
AFTER = tuple("scoped_"+name for name in ACTIONS)
ARMS = ("semantic","base","strong_auto")+BEFORE+AFTER
FOCUS = "scoped_active"
PRIMARY = tuple((FOCUS,name) for name in ("bounded_active","base","scoped_equal","scoped_masked"))
EXTRA = tuple((FOCUS,name) for name in ("scoped_auto","scoped_first","scoped_same","semantic","strong_auto"))
EXTRA += (("bounded_active","base"),("bounded_active","bounded_equal"),("bounded_active","bounded_masked"),
          ("scoped_equal","base"),("scoped_equal","bounded_equal"),("scoped_masked","bounded_masked"),
          ("scoped_auto","bounded_auto"),("strong_auto","base"))
PAIRS = PRIMARY+EXTRA
CHECKS = OUT/"checks/complete.json"


def inputs():
    existing = parents()
    assert verify_files(AUDIT)["parents"] == existing
    cfg = verify_files(PRE)
    assert cfg["code"] == sha(HERE/"scope_preflight.py") and cfg["parent"]==sha(AUDIT)
    test = verify_files(CHECKS)
    assert test["source"]==sha(PRE) and test["module"]==sha(HERE/"scope_check.py")
    assert test["test"]==sha(HERE/"test_scope.py")
    hashes = {}
    for t in TASKS:
        for key in ("controlled","impact","background"):
            f = PRIOR/"policy"/key/(t+".json")
            assert sha(f.with_suffix(".npz")) == read(f)["data"]
            hashes[f"{key}/{t}"]=sha(f)
        assert read(HISTORY/"pilot/reader"/(t+".json"))["n"]==cfg["parts"][t]["pilot"]
    return dict(parents=existing, inputs=hashes, preflight=sha(PRE), tests=sha(CHECKS),
                code={f:sha(HERE/f) for f in FILES}, audit=sha(AUDIT))


def validate():
    cfg = read(LOCK)
    assert cfg["source"]==inputs() and tuple(cfg["arms"])==ARMS
    assert cfg["primary"]==[list(p) for p in PRIMARY]
    return cfg


def lock():
    if LOCK.exists():
        return validate()
    src = inputs()
    assert not MATERIAL.exists() and not FREEZE.exists()
    meta = read(PRE)
    for t in TASKS:
        assert describe(t)==meta["parts"][t]
    pre = csvrows(OUT/"preflight.csv")
    roles = {r["task"]:r["role"] for r in pre if r["arm"]=="base"}
    assert len(roles)==len(TASKS)
    publish(LOCK,dict(source=src, parts=meta["parts"], seeds=SEEDS, seed=SEED, arms=ARMS, plans=ACTIONS,
        primary=PRIMARY, pairs=PAIRS, blocks=[8,4,16], reps=20000, model="cached Qwen3.5-9B",
        interaction="change in difference of active minus equal, computed on each paired calendar draw",
        generation=dict(temperature=0,top_p=1,max_tokens=48), horizon=64, read_budget=2, past_hours=336,
        decay_hours=48, local_kernel=.045, mass=6, previous_reader="joint", policy="adaptive",
        decision=PARAMS, roles=roles, selection=False, deployment=False, endpoint_scoring=False,
        comparison="fixed no-event history; paired reads and identical unaltered regular information",
        change="Withhold a completed observation as direct future evidence. Explicit intervals require "
               "one segment with matching subject and overlapping [start,end). Otherwise preserve old checks.",
        scope="Nested historical 80/10/10 in 2544 previous fit origins. Refit on fit + matured calibration. "
              "Prior studies trained on this prefix. Diagnostic forward replay, not an untouched holdout.",
        utc=utc()))
    print("Protocol",sha(LOCK))
    return read(LOCK)


class PrefixCases(Cases):
    """Use the original features without loading the old rule or heads fitted on the longer history."""
    def __init__(self, b, q, impact, ix):
        for z in (q,impact):
            for key in ("ids","times"):
                np.testing.assert_array_equal(z[key][ix],b[key][ix])
        np.testing.assert_array_equal(q["prior"][ix],b["p"][0][:,ix].mean(0))
        self.ids=b["ids"][ix]
        self.p=b["p"][0][:,ix].astype(float)
        self.q=q["logits"][:,ix].astype(float)
        self.h=q["hidden"][:,ix].astype(float)
        self.size=q["count"][ix]
        self.first=q["first"][ix]
        self.doc=q["slots"][ix]
        self.age=impact["age"][ix]
        self.logits=impact["logits"][ix]
        assert self.logits.shape[-1]==4 and self.q.shape[-1]==4
        assert np.isfinite(self.q).all() and np.isfinite(self.logits).all()
        assert np.isfinite(self.h).all() and np.isfinite(self.p).all()
        np.testing.assert_array_equal(self.doc,impact["slots"][ix])
        self.n,self.k=self.p.shape[1:]
        self.i=np.arange(self.n)
        self.e,self.x=effects(dict(slots=self.doc,age=self.age,logits=self.logits),self.k,library_vectors())
        self.code=np.where(self.size>=2,self.q[1].argmax(-1),0)
        for j in (1,2):
            ref=9+self.q[j,:,1:].argmax(-1)
            np.testing.assert_array_equal(self.doc[:,j],self.doc[self.i,ref])


def fit_prefix(t,c,truths,warm):
    off,slope = coefficients(Engine(warm,c.p),c.p)
    e = conservative_effect(c,t)
    utility = [train_one(c,p,truths,off[s],slope[s],e,True) for s,p in enumerate(c.p)]
    actions = {"utility_"+k:np.stack([q[k] for q in utility]) for k in utility[0]}
    params = [fit(c,truths,s) for s in range(len(SEEDS))]
    norm = dict(p=c.p, size=c.size, expected=np.stack([raw(c,c.pair(3),e), raw(c,c.pair(3,4),e)]))
    return actions,params,norm


def sealed(mark,t):
    path = mark.parent/(t+".npz")
    note = read(path.with_suffix(".json"))
    assert note["protocol"]==sha(LOCK) and note["data"]==sha(path)
    if mark.exists():
        parent = read(mark)
        assert parent["files"][path.name]==sha(path)
        assert parent["files"][t+".json"]==sha(path.with_suffix(".json"))
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def record(mark,t,start,data,**extra):
    path = mark.parent/(t+".npz")
    sig = save_npz(path,**data)
    publish(path.with_suffix(".json"),dict(protocol=sha(LOCK),task=t,data=sig,n=len(data["ids"]),
                seconds=monotonic()-start,utc=utc(),**extra))
    print(utc(),mark.parent.name,t,len(data["ids"]),sig[:12],flush=True)


def prepare(t):
    start = monotonic()
    if (MATERIAL.parent/(t+".json")).exists():
        sealed(MATERIAL,t)
        return
    b,q,d = [matrix("policy",t,k) for k in ("background","controlled","impact")]
    ix = parts(t)
    support = np.r_[ix["fit"],ix["cal"]]
    check = ix["check"]
    with receipt("policy",t) as ref:
        assert ref["reveal"][support].max() < ref["times"][check].min()
        ends = ref["reveal"][check]-1
    y = np.r_[truth(t,"fit"),truth(t,"cal")]
    learning = PrefixCases(b,q,d,support)
    model,params,norm = fit_prefix(t,learning,y,b["warm"])
    base,warm,hist = common(b,support,check,y)
    c = PrefixCases(b,q,d,check)
    assert not set(c.ids) & set(learning.ids)
    assert digest(c.ids.tolist())==read(LOCK)["parts"][t]["check"]["ids"]
    off,slope = coefficients(Engine(warm,base),base)
    semact = Engine(hist,c.p).decide(c.p[None])[0]
    columns = np.stack([routes(c,model,s) for s in range(len(SEEDS))],axis=1)
    shared = conservative_effect(c,t)
    strong = np.empty_like(base)
    effects_by_seed = []
    for s,p in enumerate(base):
        effect = .5*(shared+reading(c,p,params[s],"residual"))
        effects_by_seed.append(effect)
        ref = ordinary(c.p[s],norm,s)
        broad = columns[ACTIONS.index("auto"),s]
        strong[s] = update(p,1.5*(raw(c,broad,shared)-ref[(broad>=0).sum(1),c.i]))
    def take(arr,empty=0.,per_seed=False):
        return np.stack([np.stack([c.get(arr[s] if per_seed else arr,cols,empty)
                        for s,cols in enumerate(plan)]) for plan in columns])
    documents = take(c.doc,-1)
    assert np.all((documents[...,0]!=documents[...,1]) | (documents[...,1]<0))
    data = dict(ids=c.ids, dates=b["dates"][check], times=b["times"][check], ends=ends,
                seeds=SEEDS, plans=ACTIONS, base=base, semantic=c.p, strong=strong, semantic_pred=semact,
                off=off, slope=slope, columns=columns, documents=documents, logits=take(c.logits),
                age=take(c.age,np.inf), effect=take(effects_by_seed,per_seed=True))
    record(MATERIAL,t,start,data,training_n=len(y),training_ids=digest(learning.ids.tolist()))


def issue(t,index):
    start=monotonic()
    if (FREEZE.parent/(t+".json")).exists():
        sealed(FREEZE,t)
        return
    a=sealed(MATERIAL,t)
    ids, columns, d = a["ids"],a["columns"],a["documents"]
    valid = d>=0
    np.testing.assert_array_equal(valid,columns>=0)
    np.testing.assert_array_equal(valid[0],valid[1])
    np.testing.assert_array_equal(valid[0],valid[5])
    for j in (3,4,5):
        np.testing.assert_array_equal(d[0,:,:,0],d[j,:,:,0])
    assert np.all(a["ends"]>a["times"]) and tuple(a["plans"])==ACTIONS
    records={k:extract(index[k]) for k in np.unique(d) if k >= 0}
    requests=[Request(areas(t),int(c),int(c),int(e)) for c,e in zip(a["times"],a["ends"],strict=True)]
    flags=np.full(d.shape,NO_DOC,dtype=np.int8)
    for pos in zip(*np.nonzero(valid),strict=True):
        item = records[d[pos]]
        req = requests[pos[2]]
        assert 0 < a["age"][pos] <= 336 and a["age"][pos] == (req.cutoff-item.available)/3600
        flags[pos]=reason(item,req)
    p=a["base"]
    old=np.empty((len(ACTIONS),*p.shape))
    new=np.empty_like(old)
    prior_reason=np.zeros_like(flags)
    after_reason=np.zeros_like(flags)
    strength=np.zeros_like(a["age"])
    for j,s in np.ndindex(old.shape[:2]):
        k=(j,s)
        args=(p[s],a["logits"][k],a["age"][k],a["effect"][k])
        old[k],before=apply(*args)
        new[k],after=scoped(*args,flags[k])
        prior_reason[k],after_reason[k]=before["reason"],after["reason"]
        strength[k]=after["strength"]
        kept=after["reason"]==ACCEPTED
        dropped=(before["reason"]==ACCEPTED)&~kept
        assert not (kept & (before["reason"]!=ACCEPTED)).any()
        np.testing.assert_array_equal(new[k][~dropped.any(-1)],old[k][~dropped.any(-1)])
        np.testing.assert_array_equal(strength[k][kept],before["strength"][kept])
    stack=np.concatenate([np.stack([a["semantic"],p,a["strong"]]),old,new])
    decisions=(a["off"]+a["slope"]*stack).argmax(-1)
    decisions[0]=a["semantic_pred"]
    for j,name in enumerate(AFTER):
        no=~(after_reason[j]==ACCEPTED).any(-1)
        i=ARMS.index(name)
        np.testing.assert_array_equal(stack[i][no],p[no])
        np.testing.assert_array_equal(decisions[i][no],decisions[1][no])
    data=dict(ids=ids,dates=a["dates"],seeds=SEEDS,arms=ARMS,plans=ACTIONS,p=stack,pred=decisions,
              scope=flags,before=prior_reason,after=after_reason,strength=strength)
    record(FREEZE,t,start,data,materials=sha(MATERIAL))


def seal_all(mark):
    cfg=validate()
    if mark.exists():
        assert verify_files(mark)["protocol"]==sha(LOCK)
        return
    is_material = mark==MATERIAL
    if is_material:
        assert not FREEZE.exists()
    else:
        assert verify_files(MATERIAL)["protocol"]==sha(LOCK)
        index=docs()
    for t in TASKS:
        prepare(t) if is_material else issue(t,index)
    files={}; n=0
    for t in TASKS:
        a=sealed(mark,t)
        assert digest(a["ids"].tolist())==cfg["parts"][t]["check"]["ids"]
        n+=len(a["ids"])
        for ext in (".npz",".json"):
            files[t+ext]=sha(mark.parent/(t+ext))
    assert n==256
    publish(mark,dict(protocol=sha(LOCK),n=n,files=files,materials=None if is_material else sha(MATERIAL),
                      validation_labels_used=False,utc=utc()))
    print("Frozen",mark.parent.name,n,sha(mark))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=("lock","material","predict","check"))
    stage=ap.parse_args().stage
    if stage=="lock":
        lock()
    elif stage=="check":
        validate()
        for mark in (MATERIAL,FREEZE):
            assert verify_files(mark)["protocol"]==sha(LOCK)
        print("Verified both seals")
    else:
        seal_all(MATERIAL if stage=="material" else FREEZE)
