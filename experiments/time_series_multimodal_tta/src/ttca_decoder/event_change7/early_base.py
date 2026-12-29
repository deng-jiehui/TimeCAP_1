"""Training-only analysis. No path to the 221 calibration forecasts, review labels or paper answers."""
from pathlib import Path
import sys
DIR=Path(__file__).resolve().parent
sys.path.insert(1,str(DIR.parent/"event_window7"))
from window_base import *
from window_routes import query
from scores import permutation,matrices
from check_base import vote,stats
from audit_fit import prefix
from stream_base import baseline
from records import valid
import json

DEST=ROOT/"timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26"
STORE=WORKSPACE.parent/"change_v1"
PREFLIGHT=DEST/"screen/complete.json"
PACKAGE=DEST/"protocol.json"
PREDICTION=DEST/"sealed/complete.json"
FINISHED=DEST/"results/complete.json"
PERIODS=("learn","forward")


def index(t,p):
    m=parts(t)[0]
    if p=="learn":return list(range(3*m//5,4*m//5-1))
    if p=="forward":return list(range(4*m//5,m))
    if p=="history":return list(range(3*m//5-1))
    raise ValueError(p)


def clock(t):
    m=parts(t)[0]
    z=view(t)
    return {k:z[k][:m] if k in ("times","ids","dates","end","summary") else
            z[k][:,:m] if k in ("p","pred","off","slope") else z[k] for k in z}


def check_clock():
    assert not set(index(TASKS[0],"learn"))&set(index(TASKS[0],"forward"))
    frames={}
    for t in TASKS:
        hist,dev,late=[index(t,p) for p in ("history",*PERIODS)]
        assert hist[-1]+2==dev[0] and dev[-1]+2==late[0]
        assert dev+[dev[-1]+1]+late==points(t,"practice")
        z=clock(t)
        assert len(z["ids"])==late[-1]+1
        assert z["end"][hist[-1]]<z["times"][dev[0]] and z["end"][dev[-1]]<z["times"][late[0]]
        assert np.isfinite(z["p"][:,dev+late]).all()
        frames[t]=dict(history=hist,learn=dev,forward=late,ids=z["ids"].tolist(),old_inputs=digest(z["dates"].tolist()))
    return frames


def learning_labels(t):
    ix=index(t,"learn")
    return prefix(baseline.get_input(t),"train_y",ix[-1]+1).reshape(-1)[ix].astype(int)


def screen():
    frames=check_clock()
    inp=dict(splits=digest(frames),seeds=SEEDS,code=sha(Path(__file__)),generation=SEED,
             prior=sealed_versions(),baseline=validate_screen()["screen"],parameters="original 60/20/20 with two gaps",
             inputs=sha(MARK),roles="Only tasks passing both prior and inner skill screens inform calibration. "
             "All other tasks are descriptive negative controls, never used to rank variants.",
             limitations="These are former fitting positions. An inner chronological study only. No untouched claims.")
    if not PREFLIGHT.exists():
        assert not PACKAGE.exists() and not FINISHED.exists()
        started=monotonic()
        summary=[]
        for t in TASKS:
            z=clock(t)
            dev=index(t,"learn")
            y=learning_labels(t)
            k=len(SPEC[t]["classes"])
            decisions=z["pred"][:,dev]
            ballot=vote(decisions,k)
            f,kappa,ba,acc=matrices(y,ballot[None],k,np.ones((1,len(y))))[0,0]
            perm=permutation(y,ballot,k)
            ok=t in SCOPE and perm["permutation_p"]<.05 and kappa>0
            alt=vote(z["p"][:,dev].argmax(-1),k)
            g,k2,b2,_=matrices(y,alt[None],k,np.ones((1,len(y))))[0,0]
            stat=permutation(y,alt,k)
            summary.append(dict(task=t,n=len(dev),forward=len(index(t,"forward")),kappa=kappa,balanced_accuracy=ba,
                   accuracy=acc,macro_f1=f,**perm,maxprob_kappa=k2,maxprob_ba=b2,maxprob_f1=g,
                   maxprob_p=stat["permutation_p"],qualified=ok,
                   qualified_both=bool(ok and k2>0 and stat["permutation_p"]<.05)))
        hashes=table(PREFLIGHT.parent/"baseline.csv",summary)
        state=publish(PREFLIGHT.parent/"dates.json",frames)
        publish(PREFLIGHT,dict(spec=inp,metrics=hashes,dates=state,utc=utc(),seconds=monotonic()-started,
               balanced=[a["task"] for a in summary if a["qualified"]],
               both=[a["task"] for a in summary if a["qualified_both"]],
               totals={k:sum(len(v[k]) for v in frames.values()) for k in ("history",*PERIODS)}))
    saved=read(PREFLIGHT)
    assert digest(saved["spec"])==digest(inp)
    assert sha(PREFLIGHT.parent/"baseline.csv")==saved["metrics"] and sha(PREFLIGHT.parent/"dates.json")==saved["dates"]
    return saved


if __name__=="__main__":
    print(screen()["totals"])
    print((PREFLIGHT.parent/"baseline.csv").read_text())
