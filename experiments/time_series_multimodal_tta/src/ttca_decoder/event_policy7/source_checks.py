"""Background-only controls. No changes to existing estimates or to the event tool."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import numpy as np
from study_config import RUN, SPEC, sha, read, publish, save_npz, utc
from background import make_task,chooser
from check_base import receipt
from reader_core import Reader
from scores import table

SUPPLEMENT=("no_summary","mask_fields","mask_products")


def family(name):
    # Conservative product families used *only* for removing existing products in this control.
    tagging={"weather_model":("GFS","NAM"),"station":("station observations",),
             "bulletin":("forecast bulletin","forecast clauses"),
             "prices":("intraday quotes","Option volatility","ETF volume","US breadth"),
             "outpatient":("outpatient incidence","Clinic participation","Patient age distribution")}
    kinds=[k for k,r in tagging.items() if any(s in name for s in r)]
    assert len(kinds)==1,(name,kinds)
    return kinds[0]


def build(t,stage):
    start=monotonic()
    out=RUN/stage/"contrast"/(t+".npz")
    note=out.with_suffix(".json")
    if note.exists():
        old=read(note)
        assert old["data"]==sha(out) and old["code"]==sha(Path(__file__))
        return sha(note)
    d,q=make_task(t,stage)
    m=Reader(d)
    ix=q.ix
    with receipt(stage,t) as z:
        np.testing.assert_array_equal(q.ids[ix],z["ids"])
        history=z["history"]
    pre=read(RUN/"cal/background"/(t+".json"))["choice"]
    ctrl=pre["two_control"]
    if stage=="cal":
        groups={family(s) for s in ctrl}
        masked={}
        for k in SUPPLEMENT[1:]:
            extra=[s for s in pre["proposed"] if s not in ctrl and
                   (k=="mask_fields" or family(s) not in groups)]
            masked[k]=chooser(m,q,{"ranks":[extra]})["learned"]
    else:
        masked=read(RUN/"cal/contrast"/(t+".json"))["masked"]
    assert not set(masked["mask_fields"])&set(ctrl)
    assert not set(map(family,masked["mask_products"]))&set(map(family,ctrl))
    vals={"no_summary":m.predict(ix,[()]*len(ix),text=False)}
    counts={}
    for key,names in dict(discovered=pre["learned"],control=ctrl,semantic=pre["semantic"],**masked).items():
        ids=tuple(sorted(d.names.index(s) for s in names))
        stamp=q.available[ix][:,list(ids)]
        available=(stamp>0).all(1)&bool(ids)
        assert np.all(stamp<=d.cutoff[ix,None])
        has_value=np.ones(len(ix),bool)
        for j in ids:
            has_value&=np.isfinite(d.tools[j][ix]).any(1)
        counts[key]=dict(n=len(ix),fields=names,clock_ok=int(available.sum()),
                         finite=int((has_value&available).sum()),fallback=int((~available).sum()))
        if key in masked:
            vals[key]=m.predict(ix,[ids if ok else () for ok in available]) if ids else history
    fp=save_npz(out,ids=q.ids[ix],**vals)
    print(t,masked,flush=True)
    return publish(note,dict(stage=stage,data=fp,n=len(ix),counts=counts,masked=masked,
                         base=sha(RUN/stage/"background"/(t+".json")),code=sha(Path(__file__)),
                         seconds=monotonic()-start,utc=utc()))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=["cal","paper"])
    s=parser.parse_args().stage
    files={t:build(t,s) for t in SPEC}
    publish(RUN/s/"contrast/complete.json",dict(files=files,stage=s))
