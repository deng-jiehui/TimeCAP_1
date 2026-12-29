"""Check proposed sources in isolation and let the 9B abstain rather than fill a quota."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import numpy as np
from study_config import RUN,SPEC,SEED,sha,read,publish,save_npz,utc
from check_base import receipt
from background import make_task,chooser
from source_checks import family
from reader_core import Reader
from inference import Model

ARMS_VERIFIED=("verified","verified_removed")


def audit(physical):
    dest=RUN/"qualification.json"
    if dest.exists():
        return
    names=read(RUN/"discovery.json")["records"]
    qs=[]
    labels=[]
    for t,s in SPEC.items():
        for f in names:
            # No shortlist rank, no forced number of positive recommendations.
            qs.append((s["question"]+"\nConsider just this data product: "+f+
                 "\nWould this product directly measure a relevant variable for the requested entity, "
                 "local area or closely connected market? Imagine the observation was published on time. "
                 "Do not use arbitrary cross-domain correlations. Choose A if clearly relevant to the forecast, "
                 "B if unrelated or for the wrong place, C if uncertain. Answer only with one letter.",3))
            labels.append((t,f))
    start=monotonic()
    m=Model(RUN/"qualification.sqlite",physical)
    try:
        out=m.run("anonymous product audit",qs)
        grades={t:{} for t in SPEC}
        for (t,f),(key,v) in zip(labels,out,strict=True):
            grades[t][f]=dict(key=key,p=v,verdict="ABC"[int(np.argmax(v))])
        publish(dest,dict(grades=grades,hardware=m.device,code=sha(Path(__file__)),
                          source=sha(RUN/"discovery.json"),seconds=monotonic()-start,utc=utc()))
    finally:
        m.close()


def run(stage):
    report=RUN/"qualification.json"
    grades=read(report)["grades"]
    folder=RUN/stage/"verify"
    files={}
    for t in SPEC:
        start=monotonic()
        path=folder/(t+".npz")
        manifest=path.with_suffix(".json")
        if manifest.exists():
            assert read(manifest)["data"]==sha(path)
            files[t]=sha(manifest)
            continue
        bg=read(RUN/"cal/background"/(t+".json"))["choice"]
        excluded=set(map(family,bg["two_control"]))
        d,q=make_task(t,stage)
        m=Reader(d)
        ix=q.ix
        with receipt(stage,t) as z:
            history=z["history"]
            np.testing.assert_array_equal(z["ids"],q.ids[ix])
        if stage=="cal":
            selected=[f for f,v in grades[t].items() if v["verdict"]=="A" and f in d.names]
            selected.sort(key=lambda f:-grades[t][f]["p"][0])
            kept=[f for f in selected if family(f) not in excluded]
            ranks={"verified":selected,"verified_removed":kept}
            lists={key:chooser(m,q,dict(ranks=[rank]))["learned"] for key,rank in ranks.items()}
        else:
            note=read(RUN/"cal/verify"/(t+".json"))
            lists,ranks=note["lists"],note["ranks"]
        values={}
        fallback={}
        for key,ls in lists.items():
            f=tuple(sorted(d.names.index(name) for name in ls))
            mask=(q.available[ix][:,list(f)]>0).all(1)&bool(f)
            fallback[key]=int((~mask).sum())
            if not f:
                values[key]=history
            elif set(ls)==set(bg["learned"]):
                with receipt(stage,t) as z:
                    values[key]=z["discovered"]
            else:
                values[key]=m.predict(ix,[f if available else () for available in mask])
        assert not excluded.intersection(map(family,lists["verified_removed"]))
        fp=save_npz(path,ids=q.ids[ix],**values)
        files[t]=publish(manifest,dict(stage=stage,task=t,data=fp,ranks=ranks,lists=lists,
                fallback=fallback,qualification=sha(report),code=sha(Path(__file__)),
                seconds=monotonic()-start,utc=utc()))
        print(t,lists,fallback,flush=True)
    publish(folder/"complete.json",dict(stage=stage,files=files))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["cal","paper"])
    ap.add_argument("--physical",type=int,choices=(0,1))
    a=ap.parse_args()
    if a.stage=="cal":
        audit(a.physical)
    run(a.stage)
