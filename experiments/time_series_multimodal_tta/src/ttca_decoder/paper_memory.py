"""Blind as-of retrieval, transferable case outcomes and three-seed GPU numeric controls."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import ground_data as gd
import ground_baseline as gb
from ground_reader import metadata,publish
from paper_evidence import load,align
from paper_tools_cache import ROOT
from eventllm_numeric import fit,CONFIG
from case_memory import distance,read,transfer

ARMS=("full","manual","no_events","stale","no_transfer","early","no_history")
def views(d,s,arm):
    e,p=s.events.copy(),s.p.copy()
    c=d.compact.copy()
    if arm=="no_events":
        e.fill(0.)
        if d.group=="finance":
            p.fill(0.)
    elif arm=="early" and d.group=="weather":
        e[:,3:6]=e[:,:3]
        e[:,6:]=0
    elif arm in ("early","stale"):
        # "early" is one previous market observation/report, not a future permutation.
        lag=7 if arm=="stale" else 1
        order=d.dates.argsort()
        ix=order[(np.arange(len(order))-lag).clip(0)]
        e[order]=e[ix]
        e[order[:lag]]=0
        if d.group=="finance":
            p[order]=p[ix]
            p[order[:lag]]=0
    elif arm=="no_history":
        c.fill(0.)
        if d.group=="healthcare":
            p.fill(0.)
    e=gd.scaled(e,d.tr)
    if d.group=="weather":
        a=e[:,[0,1,3,4]]
    elif d.ds=="finance_sp500":
        a=c[:,4:]
    elif d.group=="finance":
        a=np.c_[p,np.abs(p)]
    else:
        a=np.c_[p.clip(-4,4),np.sign(p)]
    if arm=="no_transfer":
        p.fill(0.)
    return (a,c,e),p


@torch.inference_mode()
def bank(d,s,arm,device):
    points,p=views(d,s,arm)
    t=lambda a:torch.as_tensor(a,device=device)
    q,tr=t(d.q),t(d.tr)
    assert int(tr.max())<int(q.min())
    score=-sum(distance(t(x.astype(np.float64)),q,tr) for x in points)
    labels=transfer(d.group,t(d.actual),t(p),tr,q)
    if arm=="no_transfer":
        assert (labels==t(d.train_y)[None]).all()
    local,ix,w=read(score,labels,d.k,32)
    pooled=(torch.nn.functional.one_hot(labels,d.k).sum(1).double()+1/d.k)/(len(tr)+1)
    return dict(local=local.cpu().numpy(),pooled=pooled.cpu().numpy(),top=ix.cpu().numpy(),
        weight=w.cpu().numpy(),classes=labels.gather(1,ix).cpu().numpy(),pivot=p)


def run(out,ds,device,physical):
    start=monotonic()
    folder=out/"memory"
    folder.mkdir(parents=True,exist_ok=True)
    name=ds+".npz"
    dst=folder/name
    proto=gd.read(out/"protocol.json")
    assert gd.sha(out/"encoder"/name)==proto["tasks"][ds]["encoder"]
    if dst.with_suffix(".json").exists():
        assert gd.sha(dst)==gd.read(dst.with_suffix(".json"))["sha256"]
        return
    d=load(out,ds)
    s=align(d,out/"agent")
    manual=align(d,out/"manual")
    arrays=dict(ids=d.ids[d.q],dates=d.dates[d.q],text=s.text[d.q],issued=s.issued,cutoff=s.cut,
        ok=s.ok,events=s.events,actual=d.actual,manual_issued=manual.issued)
    for arm in ARMS:
        mem=bank(d,manual if arm=="manual" else s,arm,device)
        for scope in ["local","pooled"]:
            prob=mem[scope]
            np.testing.assert_allclose(prob.sum(1),1.,atol=1e-6)
            arrays[arm+"_"+scope]=prob
        if arm=="full":
            arrays.update({k:v for k,v in mem.items() if k not in ["local","pooled"]})
        if arm=="no_transfer":
            np.testing.assert_array_equal(arrays["top"],mem["top"])
    labels=d.train_y
    assert set(labels)==set(range(d.k))
    history=gd.scaled(np.column_stack(gd.numeric_cards(ds,d.x)),d.tr)
    ext=gd.scaled(s.events,d.tr)
    compact=np.c_[d.compact,ext]
    designs=dict(domain=history,lr=np.c_[history,ext],compact=compact,event_only=ext)
    models=folder/"models"/ds/"c-0.1_lbfgs-lr-1_iter-200"
    models.mkdir(parents=True)
    logs={}
    for key,x in designs.items():
        log=[]
        p=[]
        for seed in gd.SEEDS:
            rec=fit(x,labels,d.k,seed,models/f"{key}_seed-{seed}.pt")
            proba=np.array(rec.pop("probs"))
            rec["validation"]=gd.metrics(d.val_y,proba[:len(d.val)].argmax(1),d.k)
            p.append(proba)
            log.append(rec)
        arrays[key]=np.stack(p)
        logs[key]=log
    if ds=="finance_nikkei":
        direct=np.digitize(s.p[d.q],[-1.,1.])
    elif d.group=="healthcare":
        direct=(s.p[d.q]>0).astype(int)
    else:
        direct=None
    arrays["direct"]=arrays["compact"] if direct is None else np.repeat(np.eye(d.k)[direct][None],3,0)
    publish(dst,lambda f:np.savez_compressed(f,**arrays))
    files={str(f.relative_to(out)):gd.sha(f) for k in ("agent","manual") for f in (out/k/ds).iterdir()}
    metadata(dst.with_suffix(".json"),dict(sha256=gd.sha(dst),source=files,encoder=gd.sha(out/"encoder"/name),
        plan=gd.sha(out/"protocol.json"),code={k:gd.sha(gd.HERE/k) for k in
        ("paper_evidence.py","paper_memory.py","case_memory.py","eventllm_numeric.py")},seconds=monotonic()-start,
        training=len(d.tr),queries=len(d.q),coverage=s.ok.sum(0).tolist(),query_coverage=s.ok[d.q].sum(0).tolist(),
        params=CONFIG,arms=ARMS,k=32,temperature=1,prior_count=1,physical_gpu=physical,logical_gpu=gd.GPU[physical],
        gpu=torch.cuda.get_device_name(),models=logs))
    print(ds,len(d.q),s.ok.sum(0),round(monotonic()-start,1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT.parent)
    p.add_argument("--physical-gpu",type=int,choices=gd.GPU,default=1)
    p.add_argument("--datasets",nargs="+",choices=gd.DS,default=gd.DS)
    args=p.parse_args()
    device=gb.device(args.physical_gpu)
    for ds in args.datasets:
        run(args.out,ds,device,args.physical_gpu)
