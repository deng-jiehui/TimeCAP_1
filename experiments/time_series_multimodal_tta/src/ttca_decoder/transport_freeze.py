"""No test outcomes. Fit bank statistics on the training prefix and seal every variant before scoring."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import ground_data as gd
import ground_baseline as gb
from ground_reader import metadata,publish
from eventcap_report import table
from paper_evidence import load,align
from paper_api import PARAM,URL
from paper_decode import default_scope
from transport_preflight import verified,OUT,FIN,ROOT
import transport_bank as tb

def code():
    return {f:gd.sha(gd.HERE/f) for f in (
        "transport_preflight.py","transport_bank.py","transport_freeze.py","transport_later.py",
        "transport_reader.py","paper_memory.py","paper_evidence.py","paper_decode.py","case_memory.py",
        "ground_score.py","guard_decode.py","paper_score.py","transport_score.py")}

def plan(src,out):
    pre=gd.read(out/"preflight.json")
    assert pre["skill"]==gd.sha(out/"skill.csv") and pre["code"]==gd.sha(gd.HERE/"transport_preflight.py")
    assert pre["source"]==gd.sha(src/"bert_run/lock.json")
    protocol=gd.read(src/"bert_run/protocol.json")
    assert pre["eligible"]=={k:v["eligible"] for k,v in protocol["tasks"].items()}
    return dict(preflight=gd.sha(out/"preflight.json"),base=pre["source"],eligible=pre["eligible"],
        blocks=protocol["blocks"],bootstrap=5000,seed=2026,training=list(gd.SEEDS),K=tb.K,
        primary=tb.PRIMARY,pairs=tb.PAIRS,extra=tb.EXTRA,code=code(),names=tb.NAMES,
        shared="Same author split and bank, old BERT weights and DeepSeek. Later finance uses same training bank and fixed rules.",
        protected="Pre-existing failed P4 controls retain per-seed original, eligible tasks use case only. No further language vote.",
        transport="Weather slots, masked distance, local peak error. Finance all standardized shocks, separate tail and direction, balance by training prior. Health increments.",
        test="Known benchmark replay + separate 2024-10/2025-09 finance transfer. No test selection. One joint lock.",
        admit="On eligible weather or finance only, compare new decoder to old cases on final third of train, purge 1/20 before. Require strictly higher F1 and nondecreasing BA. Diagnostic only.",
        control="Failed tasks excluded from any branch selection, all unprotected probes descriptive only.",
        source={ds:{name:gd.sha(out/name/(ds+".npz")) for name in ("later","later_reader")} for ds in FIN})

def admission(d,s,ok,device):
    if not ok or d.group=="healthcare":
        return False,dict(reason="control" if not ok else "unchanged")
    gap=1 if d.group=="weather" else 20
    t=2*len(d.tr)//3
    tr=d.tr[:t-gap]
    q=d.tr[t:]
    assert tr[-1]+gap<q[0] and max(d.dates[tr])<min(d.dates[q])
    h,a=tb.subset(d,s,tr,q)
    cases,_=tb.compute(h,a,device)
    scores={key:gd.metrics(d.train_y[q],cases[key][0],d.k) for key in ("no_llm","transport")}
    prev,new=scores["no_llm"],scores["transport"]
    yes=new["macro_f1"]>prev["macro_f1"] and new["balanced_accuracy"]>=prev["balanced_accuracy"]
    return yes,dict(metrics=scores,bank=len(tr),gap=gap,rows=len(q),dates=d.dates[q][[0,-1]].tolist())

def baseline(src,d,s,device,reader,rule):
    with np.load(reader) as z:
        np.testing.assert_array_equal(z["ids"],d.ids[d.q])
        np.testing.assert_array_equal(z["dates"],d.dates[d.q])
        wt=rule["curves"]["original"]["weight"]
        assert gd.read(reader.with_suffix(".json"))["source"]["language_weight"]==wt
        expected=((1-wt)*z["logits"]+wt*np.eye(3)[z["llm"]]).argmax(-1)
        np.testing.assert_array_equal(expected,z["original"])
        pred={k:z[k] for k in ["single","original","llm"]}
    pred.update(regressions(src,d,s,device))
    return pred

@torch.inference_mode()
def regressions(src,d,s,device):
    base=src/"memory"
    recipe=gd.read(base/(d.ds+".json"))
    folder=base/"models"/d.ds/"c-0.1_lbfgs-lr-1_iter-200"
    dom=gd.scaled(np.column_stack(gd.numeric_cards(d.ds,d.x)),d.tr)
    ext=gd.scaled(s.events,d.tr)
    preds={}
    for key,x in (("domain",dom),("lr",np.c_[dom,ext])):
        scores=[]
        for seed,run in zip(gd.SEEDS,recipe["models"][key],strict=True):
            p=folder/f"{key}_seed-{seed}.pt"
            assert run["seed"]==seed and gd.sha(p)==run["weights"]
            st=torch.load(p,map_location=device,weights_only=True)
            z=torch.nn.functional.linear(torch.as_tensor(x[d.q],dtype=torch.float64,device=device),
                                         st["weight"],st["bias"])
            scores.append(z.argmax(-1).cpu().numpy())
        preds[key]=np.stack(scores)
    return preds

def read_inputs(src,ds,device):
    d=load(src,ds)
    s=align(d,src/"agent")
    name=ds+".npz"
    info,rule=verified(src,ds)
    assert rule["scope"]==default_scope(ds)
    if d.group=="weather":
        s.profile=tb.profile(d,src)
    rec=gd.read(src/"memory"/(ds+".json"))
    for key,digest in rec["source"].items():
        if key.startswith("agent/"):
            assert gd.sha(src/key)==digest
    r=src/"bert_run"/"votes"/name
    meta=gd.read(r.with_suffix(".json"))
    assert meta["params"]==PARAM and meta["endpoint"]==URL and meta["sha256"]==gd.sha(r)
    with np.load(src/"memory"/name) as m,np.load(r) as v,np.load(src/"bert"/name) as b:
        for ids in [m["ids"],v["ids"],b["ids"][d.q]]:
            np.testing.assert_array_equal(ids,d.ids[d.q])
        np.testing.assert_array_equal(m["events"],s.events)
        np.testing.assert_array_equal(m["pivot"],s.p)
        np.testing.assert_array_equal(m["actual"],d.actual)
        wt=rule["curves"]["original"]["weight"]
        pred=dict(llm=v["p4"],single=np.tile(v["p3"],(3,1)),
            original=((1-wt)*b["logits"]+wt*np.eye(d.k)[v["p4"]]).argmax(-1))
        pred.update({k:m[k].argmax(2) for k in ("lr","domain")})
        if ds in FIN:
            for key,mat in regressions(src,d,s,device).items():
                np.testing.assert_array_equal(mat,pred[key])
    return d,s,rule,pred

def archive(out,name,d,audit,pred,indices,ok,admit):
    folder=out/"blind"/name
    folder.mkdir(exist_ok=True,parents=True)
    ids=d.ids[d.q[indices]]
    dates=d.dates[d.q[indices]]
    assert set(tb.NAMES)<=pred.keys() and set(tb.PREV)<=pred.keys()
    assert len(set(ids))==len(ids)==len(set(dates))
    for arm,p in pred.items():
        assert p.shape==(3,len(d.q)) and np.isin(p,np.arange(d.k)).all(),arm
    assert not admit or ok
    np.testing.assert_array_equal(pred["protected"],pred["no_llm" if ok else "original"])
    if not ok:
        for key in ("admitted","fallback_only","routed"):
            np.testing.assert_array_equal(pred[key],pred["original"])
    saved={k:v[:,indices] for k,v in pred.items()}
    trace={k:(v if k=="prior" else v[indices]) for k,v in audit.items()}
    publish(folder/(d.ds+".npz"),lambda f:np.savez_compressed(f,ids=ids,dates=dates,**saved))
    publish(folder/(d.ds+"_trace.npz"),lambda f:np.savez_compressed(f,ids=ids,dates=dates,**trace))

def run(src,out,physical):
    start=monotonic()
    config=plan(src,out)
    metadata(out/"protocol.json",config)
    print("Protocol",gd.sha(out/"protocol.json"),flush=True)
    device=gb.device(physical)
    torch.manual_seed(2026)
    np.random.seed(2026)
    rows,records={},[]
    for ds in gd.DS:
        tick=monotonic()
        d,s,rule,old=read_inputs(src,ds,device)
        ok=config["eligible"][ds]
        admit,stats=admission(d,s,ok,device)
        cases,audit=tb.compute(d,s,device)
        pred=tb.assemble(cases,audit,old,ok,rule["t"],admit)
        idx=np.arange(len(d.val),len(d.q))
        with np.load(src/"bert_run"/"blind"/(ds+".npz")) as f:
            np.testing.assert_array_equal(f["ids"],d.ids[d.test])
            np.testing.assert_array_equal(f["dates"],d.dates[d.test])
            for k in tb.PREV:
                np.testing.assert_array_equal(pred[k][:,idx],f[k])
            for k in ("joint_guard","appended"):
                pred[k]=np.pad(f[k],((0,0),(len(d.val),0)),constant_values=0)
        archive(out,"author",d,audit,pred,idx,ok,admit)
        # No selection on this validation table. Only evaluate previously eligible dates.
        ix={uid:i for i,uid in enumerate(d.ids[d.val])}
        val=np.array([ix[k] for k in rule["calibration_ids"]])
        for key,matrix in pred.items():
            if key in ("joint_guard","appended"):
                continue
            for seed,p in zip(gd.SEEDS,matrix,strict=True):
                records.append(dict(dataset=ds,arm=key,seed=seed,**gd.metrics(d.val_y[val],p[val],d.k)))
        if ds in FIN:
            input_file=out/"later"/(ds+".npz")
            reader=out/"later_reader"/(ds+".npz")
            for path in [input_file,reader]:
                assert gd.sha(path)==gd.read(path.with_suffix(".json"))["sha256"]
            meta=gd.read(reader.with_suffix(".json"))
            assert meta["params"]==PARAM and meta["endpoint"]==URL
            with np.load(input_file) as f:
                later,ev=tb.extend(d,s,f)
            later_old=baseline(src,later,ev,device,reader,rule)
            lc,ta=tb.compute(later,ev,device)
            future=tb.assemble(lc,ta,later_old,ok,rule["t"],admit)
            archive(out,"later",later,ta,future,np.arange(len(later.q)),ok,admit)
        rows[ds]=dict(eligible=ok,admitted=admit,check=stats,margin=rule["t"],
            n_train=len(d.tr),n_cal=len(val),n_test=len(idx),seconds=monotonic()-tick)
        print(ds,ok,admit,len(idx),round(monotonic()-tick,2),flush=True)
    table(out/"validation.csv",records)
    hashes={str(f.relative_to(out)):gd.sha(f) for f in (out/"blind").rglob("*.npz")}
    assert len(hashes)==18
    metadata(out/"lock.json",dict(files=hashes,protocol=gd.sha(out/"protocol.json"),tasks=rows,
        validation=gd.sha(out/"validation.csv"),seconds=monotonic()-start,physical=physical,
        logical=gd.GPU[physical],gpu=torch.cuda.get_device_name(),torch=torch.__version__))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src",type=Path,default=ROOT.parent)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--physical-gpu",type=int,choices=gd.GPU,default=1)
    a=p.parse_args()
    run(a.src,a.out,a.physical_gpu)
