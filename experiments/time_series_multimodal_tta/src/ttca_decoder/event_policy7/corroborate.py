"""Independent product endorsement AND initial nomination; no selective backfill."""
from argparse import ArgumentParser
from time import monotonic
from pathlib import Path
from study_config import RUN,SPEC,read,publish,sha,utc,save_npz
from check_base import receipt
from source_checks import family
from background import make_task,chooser
from reader_core import Reader
from trajectories import load
import numpy as np

CONFIRMED=("confirmed","confirmed_removed")


def build(t,stage):
    start=monotonic()
    path=RUN/stage/"agree"/(t+".npz")
    note=path.with_suffix(".json")
    if note.exists():
        assert read(note)["data"]==sha(path)
        return sha(note)
    q0=read(RUN/"cal/background"/(t+".json"))["choice"]
    grades=read(RUN/"qualification.json")["grades"][t]
    d,q=make_task(t,stage)
    m=Reader(d)
    if stage=="cal":
        group=set(map(family,q0["two_control"]))
        kept=[s for s in q0["proposed"] if grades[s]["verdict"]=="A"]
        isolated=[s for s in kept if family(s) not in group]
        lists={}
        for key,names in zip(CONFIRMED,(kept,isolated),strict=True):
            lists[key]=chooser(m,q,dict(ranks=[names]))["learned"]
    else:
        lists=read(RUN/"cal/agree"/(t+".json"))["lists"]
    with receipt(stage,t) as z:
        np.testing.assert_array_equal(q.ids[q.ix],z["ids"])
        reuse={():z["history"]}
        for name,flag in (("discovered","learned"),("semantic","semantic"),("control","two_control")):
            if q0[flag]:
                reuse[tuple(sorted(q0[flag]))]=z[name]
    for key,names in read(RUN/stage/"verify"/(t+".json"))["lists"].items():
        if names:
            reuse[tuple(sorted(names))]=load(stage,t,"verify")[key]
    vals={}
    fallback={}
    for key,ls in lists.items():
        names=tuple(sorted(ls))
        ids=tuple(sorted(d.names.index(s) for s in ls))
        active=(q.available[q.ix][:,list(ids)]>0).all(1)&bool(ids)
        fallback[key]=int((~active).sum())
        if names not in reuse:
            reuse[names]=m.predict(q.ix,[ids if ok else () for ok in active])
        vals[key]=reuse[names]
    fp=save_npz(path,ids=q.ids[q.ix],**vals)
    print(t,lists,fallback,flush=True)
    return publish(note,dict(stage=stage,task=t,data=fp,lists=lists,fallback=fallback,
                base=sha(RUN/stage/"background"/(t+".json")),verified=sha(RUN/stage/"verify"/(t+".json")),
                code=sha(Path(__file__)),seconds=monotonic()-start,utc=utc()))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["cal","paper"])
    stage=ap.parse_args().stage
    files={t:build(t,stage) for t in SPEC}
    publish(RUN/stage/"agree"/"complete.json",dict(files=files,stage=stage))
