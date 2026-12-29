"""Learn a two-field reading recipe on past origins, then stop changing it.

The learner receives the same catalog for all questions. Only the official
task adapter handles native class boundaries and units. Discovery never
depends on calibration or test labels.
"""
from argparse import ArgumentParser
from contextlib import nullcontext
from itertools import combinations
from time import monotonic
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
import numpy as np
from study_config import (RUN, SOURCE, SPEC, SEEDS, FITS, PAPER, HIST, WINDOWS,
                          PRE, save_npz, sha, publish, utc, read, load_config)
from audit_fit import prefix
from registry import library, align
from cohort import Task
from reader_core import Reader
from gain import solve
import paper_inputs


def make_task(t,stage):
    spec=SPEC[t]
    paper=stage=="paper"
    if paper:
        if not (RUN/"lock.json").exists():
            raise PermissionError("Lock the model before full official refit")
        d=paper_inputs.base(t,False)
        fit=d.m
        ix=np.arange(d.c,d.n)
        assert len(ix)==read(PAPER/"design.json")["order"][t]["n"]
        train_y=d.y
    else:
        src=WINDOWS/"encoder"/(t+".npz")
        assert sha(src)==read(WINDOWS/"preflight.json")["tasks"][t]["sha256"]
        m=int(read(WINDOWS/"preflight.json")["tasks"][t]["n_train"])
        fit=3*m//5-1
        stop=4*m//5
        ix=np.arange(fit+1,stop)
        assert fit==int(PRE[t]["fit"]) and len(ix)==int(PRE[t]["n"])
        fields={name:prefix(src,name,stop).ravel() for name in ("ids","dates")}
        with np.load(src,allow_pickle=False) as z:
            shape=z["x"].shape[1:]
        fields["x"]=prefix(src,"x",stop).reshape(stop,*shape)
        train_y=prefix(src,"train_y",fit).ravel().astype(int)
        fields.update(tr=np.arange(fit),train_y=train_y,logits=np.empty((0,len(spec["classes"]))))
        with patch.object(paper_inputs,"history",return_value=nullcontext(fields)):
            d=paper_inputs.base(t,True)
    n=d.n
    path=HIST/"vectors"/(t+"_history.npz")
    note=read(path.with_suffix(".json"))
    assert note["output"]==sha(path) and note["model"]=="Qwen3-Embedding-0.6B"
    np.testing.assert_array_equal(prefix(path,"ids",n).ravel(),d.ids)
    words=prefix(path,"vector",n).astype(float)
    src=(HIST if paper else WINDOWS)/"encoder"/(t+".npz")
    texts=prefix(src,"texts",n).ravel()
    feeds, clocks, dates = library(paper)
    ts,days=clocks[t][:n],dates[t][:n]
    np.testing.assert_array_equal(dates[t][:n],d.dates.astype("datetime64[D]").astype(np.int64)*86400)
    names,tools,available=[],[],[]
    for feed in feeds:
        x,stamp=align(feed,ts,days)
        if np.isfinite(x[:fit]).any():
            names.append(feed.name)
            tools.append(x)
            available.append(stamp)
    obj=Task(spec["question"],tuple(spec["classes"]),d.x,d.h,words,d.cuts,texts,
             d.target[:fit],train_y,tuple(names),tuple(tools),ts)
    q=NS(ids=d.ids,dates=d.dates,ix=ix,available=np.stack(available,axis=1))
    assert obj.m==fit and len(d.ids)==n and max(ts[:fit]) < min(ts[ix])
    return obj,q


def chooser(m,info,query):
    """Rank on preceding training dates, reserving an embargo before any update."""
    labels=m.truth
    actual=m.d.names
    ranks=[list(dict.fromkeys(actual.index(s) for s in v if s in actual)) for v in query["ranks"]]
    eligible=list(dict.fromkeys(j for rank in ranks for j in rank))
    pairs=list(combinations(eligible,2)) or [(j,) for j in eligible] or [()]
    earlier=np.stack([m.earlier_p(pair) for pair in pairs])
    obs=info.available[m.rows]
    # A missing field falls back to the same history forecast, including during training.
    for i,pair in enumerate(pairs):
        good=(obs[:,list(pair)]>0).all(axis=1)
        earlier[i,~good]=m.earlier_p(())[~good]
    loss=np.square(earlier-labels[None]).sum(axis=2)
    # No crossing over the reveal date. One full origin left as an embargo.
    prev=np.vstack([np.zeros((2,len(pairs))),np.cumsum(loss.T,axis=0)[:-2]])
    winner=prev.argmin(1)
    path=earlier[winner,np.arange(len(m.rows))]
    picked=int(loss.mean(1).argmin())
    return dict(semantic=[actual[i] for i in pairs[0]],learned=[actual[i] for i in pairs[picked]],
                proposed=[actual[i] for i in eligible],pairs=len(pairs),path=path,
                applied=[[actual[i] for i in pairs[z]] for z in winner],
                training_brier=list((.5*loss.mean(axis=1)).astype(float)))


def build_one(t,stage,disc):
    start=monotonic()
    folder=RUN/stage/"background"
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/(t+".json")
    if file.exists():
        note=read(file)
        assert note["data"]==sha(file.with_suffix(".npz")) and note["code"]==sha(Path(__file__))
        return sha(file)
    d,q=make_task(t,stage)
    m=Reader(d)
    ix=q.ix
    receipts={}
    old={}
    if stage=="cal":
        choice=chooser(m,q,disc)
        path=choice.pop("path")
        trace=choice.pop("applied")
        assert int(m.rows[0])==FITS[t]["policy_start"]
        ref=SOURCE/"baseline"/(t+".npz")
        assert sha(ref)==read(SOURCE/"preflight.json")["predictions"][t]
        with np.load(ref) as z:
            np.testing.assert_array_equal(z["ids"],q.ids[ix])
            old[()]=z["prob"]
        e=RUN/"policy"/"background"/(t+".npz")
        means=save_npz(e,ids=q.ids[m.rows],dates=q.dates[m.rows],times=d.cutoff[m.rows],
                       base=path,history=m.earlier_p(()),summary=d.texts[m.rows],
                       inputs=d.x[m.rows],reveal=d.cutoff[m.rows+1]+1)
        receipts=dict(training=means,training_trace=trace)
        choice["two_control"]=[d.names[j] for j in m.fixed(2)]
    else:
        choice=read(RUN/"cal/background"/file.name)["choice"]
    def predict(names):
        idx=tuple(sorted(d.names.index(k) for k in names if k in d.names))
        if idx not in old:
            good=(q.available[ix][:,list(idx)]>0).all(axis=1)
            old[idx]=m.predict(ix,[idx if mask else () for mask in good])
        return old[idx]
    prob={}
    for name,ls in {"history":[], "control":choice["two_control"], "semantic":choice["semantic"],
                    "discovered":choice["learned"], "proposals":choice["proposed"],
                    "all":list(d.names)}.items():
        prob[name]=predict(ls)
    warm=m.warm()
    saved=save_npz(file.with_suffix(".npz"),ids=q.ids[ix],dates=q.dates[ix],times=d.cutoff[ix],seeds=SEEDS,
                   summary=d.texts[ix],inputs=d.x[ix],warm=warm,**prob)
    print(t,choice["learned"],"candidates",choice["pairs"],flush=True)
    return publish(file,dict(n=len(ix),stage=stage,fit=d.m,choice=choice,data=saved,**receipts,
                             discovery=sha(RUN/"discovery.json"),code=sha(Path(__file__)),
                             seconds=monotonic()-start,utc=utc()))


def build(stage):
    load_config()
    disc=read(RUN/"discovery.json")["agent"]
    files={t:build_one(t,stage,disc[t]) for t in SPEC}
    publish(RUN/stage/"background/complete.json",dict(stage=stage,files=files))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stage",choices=("cal","paper"))
    build(p.parse_args().stage)
