"""Chronological inputs for a common classification head. Old forecasts are for comparisons only."""
from pathlib import Path
from types import SimpleNamespace
import argparse
from time import monotonic
import numpy as np
import ground_data as gd
from paper_tools_cache import RUNS
from paper_evidence import load,align
from transport_preflight import run as old_skill
from bias_pre import U,SRC,FIN,archive
from bias_data import full
from ground_reader import metadata
from eventcap_report import table
import spx_archive as sp

OUT=RUNS/"timecap_mass_c0.1_h64_s2022-26"
EARLY={"fresh":sp.OUT,"long":sp.LONG_OUT}
SEED=2026

def early(scope):
    path=EARLY[scope]/"inputs"/(sp.DS+".npz")
    assert gd.sha(path)==gd.read(path.with_suffix(".json"))["sha256"]
    y=sp.outcomes(EARLY[scope],sp.DS,"trainval")
    with np.load(path) as z:
        n=len(z["dates"])
        a,b=3*n//5,4*n//5
        assert len(y)==b
        d=SimpleNamespace(ds=sp.DS,group="finance",k=3,x=z["x"],dates=z["dates"],ids=z["ids"],
            tr=np.arange(a),val=np.arange(a,b),test=np.arange(b,n),train_y=y[:a],val_y=y[a:],q=np.arange(a,n))
        d.actual=100*(d.x[1:a+1,-1,0]/d.x[:a,-1,0]-1)
        np.testing.assert_array_equal(np.digitize(d.actual,[-1.,1.]),d.train_y)
        s=SimpleNamespace(p=np.zeros(n),events=np.zeros((n,0)),cut=z["cutoff"])
    return d,s


def dataset(scope,ds,device=None):
    if scope in EARLY:
        assert ds==sp.DS
        d,s=early(scope)
    elif scope=="archive":
        d,s=archive(ds)
    elif scope=="original" and device is not None:
        d,s,periods,_=full(ds,device)
        return d,s,periods
    else:
        assert scope=="original"
        d=load(SRC,ds)
        s=align(d,SRC/"agent")
    return d,s,{scope:d.test}


def rank_control(d):
    """One scalar comparator. Training outcomes never determine the evaluation sample count."""
    vol=d.x[:,-2,1]
    prior=(d.train_y!=1).mean()
    # Calibration-free comparator: query risk rank among training observations.
    risk=(vol[d.q,None]>vol[d.tr]).mean(1)
    yesterday=d.x[d.q,-1,0]/d.x[d.q,-2,0]-1
    return np.where(risk>1-prior,2*(yesterday<0),1)


def preflight(out):
    tick=monotonic()
    np.random.seed(SEED)
    out.mkdir(parents=True,exist_ok=False)
    old_skill(SRC,out)
    rows=[]
    for scope in ["original","archive",*EARLY]:
        d,s,_=dataset(scope,sp.DS)
        n=len(d.val)//2
        y=d.val_y[:n]
        p=rank_control(d)[:n]
        for kind,a,b,c in [("three",y,p,3),("event",(y!=1).astype(int),(p!=1).astype(int),2)]:
            info=gd.skill(a,b,c,SEED)
            rows.append(dict(scope=scope,task=kind,**info))
            print(scope,kind,round(info["kappa"],3),round(info["balanced_accuracy"],3),info["kappa_permutation_p"])
    table(out/"base.csv",rows)
    metadata(out/"pre.json",dict(seed=SEED,seconds=monotonic()-tick,code=gd.sha(__file__),
        source=gd.sha(U/"lock.json"),files={p.name:gd.sha(p) for p in out.iterdir()},
        rule="No SP500 selection, including the 2 new periods. Numerical fit only. No external vote gate."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    preflight(p.parse_args().out)
