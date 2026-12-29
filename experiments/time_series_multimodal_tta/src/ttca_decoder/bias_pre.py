"""Skill audit before fitting new decoders. Does not ask for any test outcome."""
import argparse
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import numpy as np
import torch
import ground_data as gd
import ground_baseline as gb
import bias_archive as ba
from bias_calendar import tokyo_sessions
from paper_evidence import history
from paper_memory import bank
from paper_tools_cache import RUNS
from transport_preflight import ROOT,FIN,OUT as T,run as existing
from transport_forward import OUT as F
from ground_reader import metadata
from eventcap_report import table

U=RUNS/"timecap_bias_state_c0.1_k32_s2022-26"
SRC=ROOT.parent

def archive(ds):
    path=ba.OUT/"inputs"/(ds+".npz")
    assert gd.sha(path)==gd.read(path.with_suffix(".json"))["sha256"]
    with np.load(path) as f:
        x=f["x"]
        a,b=ba.A,ba.B
        y=ba.outcomes(ba.OUT,ds,"trainval")
        d=SimpleNamespace(ds=ds,group="finance",k=3,ids=f["ids"],dates=f["dates"],x=x,
           tr=np.arange(a),val=np.arange(a,b),test=np.arange(b,len(x)),q=np.arange(a,len(x)),
           train_y=y[:a],val_y=y[a:])
        s=SimpleNamespace(events=f["events"],p=f["pivot"],issued=f["issued"],cut=f["cutoff"],ok=f["issued"]!="")
        np.testing.assert_array_equal(tokyo_sessions(s.cut,d.dates),f["japan_sessions"])
    assert (s.issued==s.cut[:,None]).all() and (s.cut<d.dates).all()
    d.compact,d.actual=history(d)
    return d,s

def preflight(out,physical):
    start=monotonic()
    out.mkdir(parents=True,exist_ok=False)
    np.random.seed(2026)
    device=gb.device(physical)
    torch.manual_seed(2026)
    existing(SRC,out)
    assert gd.read(out/"preflight.json")["eligible"]==gd.read(T/"protocol.json")["eligible"]
    rows=[]
    for ds in FIN:
        d,s=archive(ds)
        d.q=d.val[:len(d.val)//2]
        v=bank(d,s,"full",device)
        base=v["pooled" if ds==FIN[1] else "local"].argmax(1)
        a=gd.skill(d.val_y[:len(d.q)],base,3,2026)
        ok=bool(a["kappa"]>0 and a["kappa_permutation_p"]<.05)
        print("archive",ds,ok,a,flush=True)
        rows.append(dict(dataset=ds,base="no_llm",eligible=ok,**a))
    table(out/"archive_skill.csv",rows)
    metadata(out/"audit.json",dict(seconds=monotonic()-start,physical=physical,logical=gd.GPU[physical],
        gpu=torch.cuda.get_device_name(),archive={r["dataset"]:r["eligible"] for r in rows},
        split="archive 1056/176 calibration/176 select/352 test. No selection on failed controls.",
        files={f.name:gd.sha(f) for f in out.iterdir()},code=gd.sha(__file__)))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical",type=int,required=True,choices=list(gd.GPU))
    p.add_argument("--out",type=Path,default=U)
    a=p.parse_args()
    preflight(a.out,a.physical)
