"""Grade both sealed families in one pass. Existing primary calibration is not rerun."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import monotonic
from study_config import RUN,SPEC,TOTAL,SEEDS,read,sha,publish,utc,load_config,digest
from score_locked import panels,metrics,differences,bounds,open_reference,MEASURES
from check_base import cal_labels
from supplement import combined,LOCATION,NAMES,PAIRS,PLAN
from policy_eval import ARMS
from scores import table,correct_test
import numpy as np


def supplemental(out,p,arms,block,stage,config):
    if block==8:
        for a in NAMES:
            j=arms.index(a)
            info=dict(task=p.task,n=p.n,arm=a)
            row=dict(info)
            for col,key in enumerate(MEASURES):
                x=p.draws[:,j,col]
                lo,hi,num=bounds(x)
                row.update({key:float(x[0]),key+"_sd":float(p.estimates[j,:,col].std(ddof=1)),
                    key+"_lo":lo,key+"_hi":hi,key+"_valid":num})
            out["metrics"].append(row)
            for r,seed in enumerate(SEEDS):
                out["seeds"].append(dict(**info,seed=seed,**dict(zip(MEASURES,p.estimates[j,r],strict=True))))
            if stage=="paper":
                comp=dict(info)
                for key,name in (("f1","paper_f1"),("auroc","paper_auc")):
                    ref=float(np.mean([config[name][list(SPEC).index(t)] for t in p.tasks]))
                    gap=row[key]-ref
                    comp.update({key+"_reference":ref,key+"_delta":gap,key+"_above_rounding":gap>.0005})
                out["published"].append(comp)
    for a,b in PAIRS:
        i,j=arms.index(a),arms.index(b)
        diff=p.draws[:,i]-p.draws[:,j]
        test=correct_test(p.right[i],p.right[j])
        row=dict(task=p.task,n=p.n,left=a,right=b,block=block,primary=False,**test,
                 p_bonferroni=min(1.,len(PAIRS)*test["mcnemar_p"]))
        for col,key in enumerate(MEASURES):
            x=diff[:,col]
            lo,hi,num=bounds(x)
            row.update({key:float(x[0]),key+"_lo":lo,key+"_hi":hi,key+"_valid":num})
        left,right,_=bounds(diff[:,0],len(PAIRS))
        row.update(f1_adjusted_lo=left,f1_adjusted_hi=right)
        out["paired"].append(row)


def collect(bank,y,stage,config,reps):
    out=defaultdict(list)
    names=ARMS+NAMES
    if stage=="cal":
        # Only retain the frozen comparators needed for new paired differences.
        keep=tuple(a for a in ARMS if any(a in pair for pair in PAIRS))+NAMES
        for d in bank.values():
            for name in ("pred","p"):
                d[name]=d[name][[names.index(a) for a in keep]]
        names=keep
    for block in (8,4,16):
        t0=monotonic()
        for panel in panels(bank,y,block,reps):
            if stage=="paper":
                if block==8:
                    metrics(out,panel,stage,config)
                differences(out,panel,block)
            supplemental(out,panel,names,block,stage,config)
        print(utc(),stage,block,reps,round(monotonic()-t0,1),flush=True)
    return out


def code_lock():
    return {f:sha(Path(__file__).with_name(f+".py")) for f in ("joint_review","score_locked","freeze_results")}


def run(stage,approval=None):
    start=monotonic()
    dest=(RUN if stage=="paper" else LOCATION)/stage/"assessment"
    if (dest/"complete.json").exists():
        assert all(sha(dest/k)==v for k,v in read(dest/"complete.json")["files"].items())
        print("complete, no outcome access")
        return
    if stage=="paper" and (dest.exists() or not approval or not approval.strip()):
        raise PermissionError("No new explicit approval, or previous review marker already exists")
    cfg=load_config()
    bank=combined(stage)
    proofs=[sha(RUN/stage/"predictions/frozen.json"),sha(LOCATION/stage/"frozen.json")]
    seal=digest(proofs)
    assert all(tuple(z["arms"])==ARMS+NAMES for z in bank.values())
    if stage=="cal":
        dest.mkdir(exist_ok=True)
        truth={t:cal_labels(t,z["ids"]) for t,z in bank.items()}
    else:
        rehearsal=read(LOCATION/"cal/assessment/complete.json")
        assert rehearsal["design"]==sha(PLAN) and rehearsal["code"]==code_lock()
        assert read(RUN/"cal/assessment/complete.json")["code"]==code_lock()["score_locked"]
        truth=open_reference(bank,dest,seal,approval)
    assert sum(map(len,truth.values()))==TOTAL[stage]
    out=collect(bank,truth,stage,cfg,cfg["replicates"])
    del truth
    files={k+".csv":table(dest/(k+".csv"),v) for k,v in out.items()}
    publish(dest/"complete.json",dict(stage=stage,files=files,code=code_lock(),targets=TOTAL[stage],
        proof=proofs,seal=seal,design=sha(PLAN),lock=sha(RUN/"lock.json"),exploratory=NAMES,
        groups=len(out["metrics"])//8,seconds=monotonic()-start,utc=utc()))
    for r in out["metrics"]:
        if r["task"]=="equal7":
            print(r["arm"],*[round(r[k]*100,4) for k in ("f1","f1_sd","auroc")])


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["cal","paper"])
    ap.add_argument("--approval")
    a=ap.parse_args()
    run(a.stage,a.approval)
