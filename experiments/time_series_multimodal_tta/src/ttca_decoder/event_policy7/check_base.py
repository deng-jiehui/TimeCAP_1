"""Calibration-only base preflight. Negative controls never rank designs."""
from time import monotonic
from pathlib import Path
from study_config import RUN, SPEC, PRE, WINDOWS, sha, read, publish, utc, QUALIFIED, SEEDS
from scores import METRICS, table, permutation, matrices, auc, calibration_labels
from gain import solve
import numpy as np

METHODS=("history","semantic","control","discovered","proposals","all")


def cal_labels(t,ids):
    p=WINDOWS/"encoder"/(t+".npz")
    assert sha(p)==read(WINDOWS/"preflight.json")["tasks"][t]["sha256"]
    lo=int(PRE[t]["fit"])+1
    hi=lo+len(ids)
    with np.load(p,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"][lo:hi],ids)
    return calibration_labels(p,lo,hi).astype(int)


def vote(a,k):
    return (np.eye(k)[a].sum(axis=0)+.1*np.eye(k)[a[0]]).argmax(-1)


def stats(y,act,prob):
    k=prob.shape[-1]
    data=matrices(y,act,k,np.ones((1,len(y))))[0]
    return np.column_stack([data,[auc(y,p) if len(set(y))==k else np.nan for p in prob]])


def receipt(stage,t):
    folder=RUN/("cal" if stage=="policy" else stage)/"background"
    f=folder/(t+".json")
    assert sha(f)==read(folder/"complete.json")["files"][t]
    p=RUN/stage/"background"/(t+".npz")
    assert sha(p)==read(f)["training" if stage=="policy" else "data"]
    return np.load(p,allow_pickle=False)


def run():
    target=RUN/"screen.json"
    if target.exists():
        assert read(target)["table"]==sha(RUN/"screen.csv")
        print(read(target)["eligible"])
        return
    start=monotonic()
    rows,allowed=[],[]
    for t in SPEC:
        with receipt("cal",t) as z:
            y=cal_labels(t,z["ids"])
            for name in METHODS:
                p=z[name]
                k=p.shape[-1]
                act=np.stack([solve(z["warm"],q,q).pred for q in p])
                pred=vote(act,k)
                info=permutation(y,pred,k)
                m=matrices(y,pred[None],k,np.ones((1,len(y))))[0,0, :3]
                v=stats(y,act,p)
                if m[1]<=0:
                    info["role"]="negative control"
                rows.append(dict(task=t,arm=name,n=len(y),kappa=m[1],balanced_accuracy=m[2],
                                 f1=v[:,0].mean(),f1_sd=v[:,0].std(ddof=1),auc=v[:,4].mean(),**info))
                if name=="discovered":
                    print(t,round(m[1],4),round(m[2],4),round(info["permutation_p"],4),info["role"],flush=True)
                    if info["role"]=="informative" and t in QUALIFIED:
                        allowed.append(t)
    fp=table(RUN/"screen.csv",rows)
    assert allowed
    publish(target,dict(table=fp,eligible=allowed,config=sha(RUN/"config.json"),
                        numeric=sha(RUN/"cal/background/complete.json"),utc=utc(),seconds=monotonic()-start))
    print("eligible intersection",allowed)


if __name__=="__main__":
    run()
