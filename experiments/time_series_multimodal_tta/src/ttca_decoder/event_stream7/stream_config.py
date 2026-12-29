"""Separate inner development experiment. No route to the original endpoint or the previous review."""
from pathlib import Path
import os,sys
from time import monotonic
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/"event_free7"))
from free_config import (ROOT,OUT as PREVIOUS,INDEX as LEGACY_DOCS,HOURS,CACHE,PAPER,
                         HIST,HISTORY,SOURCE,WINDOWS,SPEC,SEED,SEEDS,TASKS,
                         parts as previous_parts,read,sha,digest,utc,publish,save_npz,DAY)

OUT=ROOT/"timecap_event_stream7_qwen35_9b_h64_b2_tok48_s2022-26"
BASE=OUT/"base"
SCREEN=BASE/"complete.json"
BANK=OUT/"releases"
LOCK=OUT/"plan.json"
SEAL=OUT/"freeze/complete.json"
SCORE=OUT/"assessment/complete.json"
ARCHIVE=CACHE.parent/"stream_v1"
SPLITS=("fit","cal","review")
TOTAL=dict(fit=669,cal=221,review=231,gaps=14)
PARTITION=OUT/"partition.json"
PREVSIG="4e29780ab815f1c24c82b384d8628ddceb1febc8e7f54a2ba153d82fd795350c"


def parts(t):
    n=previous_parts(t)[0]
    a,b=3*n//5,4*n//5
    return a-1,range(a,b-1),range(b,n)


def rows(t,phase):
    m,a,b=parts(t)
    return np.array(dict(fit=range(m),cal=a,review=b)[phase],int)


def stage(t):
    v=np.full(parts(t)[-1].stop,"gap",dtype="U8")
    for k in SPLITS:
        v[rows(t,k)]=k
    return v


def previous():
    from check_free import untouched
    assert sha(PREVIOUS/"predictions/frozen.json")==PREVSIG
    assert read(PREVIOUS/"assessment/complete.json")["freeze"]==PREVSIG
    return dict(free=PREVSIG,endpoint=untouched())


def register():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    np.random.seed(SEED)
    assert sum(parts(t)[2].stop for t in TASKS)==sum(TOTAL.values())
    assert all(sum(len(rows(t,k)) for t in TASKS)==TOTAL[k] for k in SPLITS)
    return publish(PARTITION,dict(seed=SEED,train_seeds=SEEDS,previous=previous(),totals=TOTAL,
        partitions={t:{k:rows(t,k).tolist() for k in SPLITS} for t in TASKS},
        framing="60/20/20 from earlier training support only. Previously fit, not untouched benchmark.",
        split_code=sha(Path(__file__)),selection="informative calibration only; no review feedback"))


def qualified():
    return tuple(t for t,r in read(SCREEN)["roles"].items() if r=="informative")
