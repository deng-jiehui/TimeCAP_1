"""Single-open assessment. No model code runs after outcome access."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
from hashlib import sha256
from io import BytesIO
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
from paired import draws,MEASURES
from scores import table,time_blocks,correct_test
from study_config import SEEDS, RUN, SPEC, TOTAL, CLOCK, sha, read, publish, utc, load_config
from check_base import vote, cal_labels, stats
from freeze_results import checked,native_order,PRIOR
from policy_eval import ARMS,PRIMARY,EXTRA


@dataclass
class Panel:
    tasks: tuple
    n: int
    draws: np.ndarray
    estimates: np.ndarray
    right: np.ndarray

    @property
    def task(self):
        return self.tasks[0] if len(self.tasks)==1 else "equal7"


def bounds(v, tests=1):
    samp=v[1:][np.isfinite(v[1:])]
    if len(samp)==0:
        return None,None,0
    q=.025/tests
    a,b=np.quantile(samp,[q,1-q])
    return float(a),float(b),len(samp)


def panels(bank,truth,block,reps):
    w=time_blocks({t:z["dates"].tolist() for t,z in bank.items()},CLOCK,block,reps)
    all_panels=[]
    for t,z in bank.items():
        y=truth[t]
        d=draws(y,z["pred"],z["p"],w[t])
        if not np.isfinite(d[0]).all():
            raise RuntimeError("Class absent from full-sample point estimate")
        # Cross-check counts, the fixed class alphabet and AUC independently.
        cmp=stats(y,z["pred"].reshape(-1,len(y)),z["p"].reshape(-1,len(y),z["p"].shape[-1]))
        np.testing.assert_allclose(d[0].reshape(-1,len(MEASURES)),cmp,atol=1.e-8)
        correct=np.stack([vote(h,z["p"].shape[-1])==y for h in z["pred"]])
        item=Panel((t,),len(y),d.mean(axis=2),d[0].copy(),correct)
        del d
        all_panels.append(item)
        yield item
    yield Panel(tuple(bank),sum(p.n for p in all_panels),
          np.mean([q.draws for q in all_panels],axis=0),np.mean([q.estimates for q in all_panels],axis=0),
          np.concatenate([q.right for q in all_panels],axis=1))


def metrics(out,panel,stage,config):
    for i,arm in enumerate(ARMS):
        meta=dict(task=panel.task,n=panel.n,arm=arm)
        row=dict(meta)
        for j,m in enumerate(MEASURES):
            x=panel.draws[:,i,j]
            lo,hi,count=bounds(x)
            row.update({m:float(x[0]),m+"_sd":float(panel.estimates[i,:,j].std(ddof=1)),
                m+"_lo":lo,m+"_hi":hi,m+"_valid":count})
        out["metrics"].append(row)
        for j,seed in enumerate(SEEDS):
            out["seeds"].append(dict(**meta,seed=seed,**dict(zip(MEASURES,panel.estimates[i,j],strict=True))))
        if stage=="paper":
            r=dict(meta)
            for m,ref in [("f1","paper_f1"),("auroc","paper_auc")]:
                avg=float(np.mean([config[ref][list(SPEC).index(t)] for t in panel.tasks]))
                delta=row[m]-avg
                r.update({m+"_reference":avg,m+"_delta":delta,m+"_above_rounding":delta>.0005})
            out["published"].append(r)


def differences(out,panel,block):
    for a,b in PRIMARY+EXTRA:
        i,j=ARMS.index(a),ARMS.index(b)
        v=panel.draws[:,i]-panel.draws[:,j]
        xn=correct_test(panel.right[i],panel.right[j])
        family=len(PRIMARY) if (a,b) in PRIMARY else len(PRIMARY+EXTRA)
        row=dict(task=panel.task,n=panel.n,left=a,right=b,block=block,
                 primary=bool((a,b) in PRIMARY and panel.task=="equal7" and block==8),
                 **xn,p_bonferroni=min(1.,family*xn["mcnemar_p"]))
        for k,m in enumerate(MEASURES):
            lo,hi,c=bounds(v[:,k])
            row.update({m:float(v[0,k]),m+"_lo":lo,m+"_hi":hi,m+"_valid":c})
        low,high,_=bounds(v[:,0],family)
        row.update(f1_adjusted_lo=low,f1_adjusted_hi=high)
        out["paired"].append(row)


def summarize(stage,bank,truth,config,blocks,reps):
    out=defaultdict(list)
    for block in blocks:
        start=monotonic()
        for p in panels(bank,truth,block,reps):
            if block==8:
                metrics(out,p,stage,config)
            differences(out,p,block)
        print(utc(),stage,"paired block",block,"draws",reps,"seconds",round(monotonic()-start,1),flush=True)
    return out


def open_reference(bank,folder,seal,approval):
    # No old permission can act as a new approval. No test labels appear in the calibration path.
    if not approval or not approval.strip():
        raise PermissionError("New explicit authorization for one historical review required")
    order=native_order(bank)
    info=read(PRIOR/"truth.json")
    fingerprint=info["targets"]
    assert len(fingerprint)==64 and TOTAL["paper"]==sum(len(z["ids"]) for z in bank.values())
    folder.mkdir(exist_ok=False)
    publish(folder/"opened.json",dict(approval=approval,stage="paper",seal=seal,targets=1782,
            input_manifest=sha(PRIOR/"truth.json"),utc=utc(),code=sha(Path(__file__))))
    body=(PRIOR/"truth.npz").read_bytes()
    assert sha256(body).hexdigest()==fingerprint
    with np.load(BytesIO(body),allow_pickle=False) as z:
        truth={t:z["author_"+t][order[t]].astype(int) for t in SPEC}
    return truth


def evaluate(stage,approval=None):
    start=monotonic()
    folder=RUN/stage/"assessment"
    if (folder/"complete.json").exists():
        record=read(folder/"complete.json")
        assert all(sha(folder/k)==v for k,v in record["files"].items())
        print("already assessed; receipts verified")
        return
    if stage=="paper" and folder.exists():
        raise PermissionError("Previous assessment marker present. Do not reopen the historical labels.")
    if stage=="paper" and not approval:
        raise PermissionError("Paper cohort needs an explicit new review approval")
    bank=checked(stage)
    cfg=load_config()
    plan=read(RUN/"lock.json")
    seal=sha(RUN/stage/"predictions/frozen.json")
    if stage=="cal":
        folder.mkdir(exist_ok=True)
        truth={t:cal_labels(t,z["ids"]) for t,z in bank.items()}
    else:
        # Rehearse the identical code path on calibration first.
        cal=read(RUN/"cal/assessment/complete.json")
        assert cal["code"]==sha(Path(__file__)) and cal["lock"]==sha(RUN/"lock.json")
        truth=open_reference(bank,folder,seal,approval)
    for t,y in truth.items():
        assert y.shape==(len(bank[t]["ids"]),) and np.isin(y,np.arange(bank[t]["p"].shape[-1])).all()
    assert sum(map(len,truth.values()))==TOTAL[stage]
    result=summarize(stage,bank,truth,cfg,[plan["block"]]+plan["sensitivity"],plan["draws"])
    del truth
    output={kind+".csv":table(folder/(kind+".csv"),rows) for kind,rows in result.items()}
    publish(folder/"complete.json",dict(files=output,seal=seal,targets=TOTAL[stage],stage=stage,
               lock=sha(RUN/"lock.json"),groups=len(ARMS),seeds=SEEDS,replicates=plan["draws"],
               code=sha(Path(__file__)),seconds=monotonic()-start,utc=utc()))
    for row in result["metrics"]:
        if row["task"]=="equal7":
            print(row["arm"],*[round(row[k]*100,4) for k in ("f1","f1_sd","auroc","kappa","ba")])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stage",choices=["cal","paper"])
    p.add_argument("--approval")
    args=p.parse_args()
    evaluate(args.stage,args.approval)
