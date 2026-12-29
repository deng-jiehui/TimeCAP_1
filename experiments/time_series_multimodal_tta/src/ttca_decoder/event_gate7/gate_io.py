"""CPU-only, immutable replay. The only permitted labels are chronological policy prefixes."""
import csv
import os
from pathlib import Path
import numpy as np
from delta_config import (OUT as PRIOR, HISTORY, TASKS, SPEC, WINDOWS, SEEDS, LOCK as PARENT,
                          sha, publish, read, matrix, utc, time_indices, split, receipt, save_npz, digest)
from audit_fit import prefix
from check_base import vote
from scores import table

assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
HOME=Path(__file__).resolve().parent
OUT=PRIOR.parent/"timecap_event_gate7_qwen35_9b_h64_b2_s2022-26"
LOCK=OUT/"protocol.json"
FREEZE=OUT/"frozen.json"
AUDIT=OUT/"audit.json"
SCORE=OUT/"assessment/complete.json"
LEARN="learn"
CHECK="check"
SEED=2026


def csvrows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def inside(t,part):
    assert t in TASKS and part in (LEARN,CHECK)
    return time_indices(t,part)


def labels(t,part):
    ix=inside(t,part)
    if part==CHECK:
        assert FREEZE.is_file() and not SCORE.exists()
        assert read(FREEZE)["lock"]==sha(LOCK)
    a,b,n=split(t)
    limit=a+int(ix[-1])+1
    assert limit==(b-1 if part==LEARN else n)
    src=WINDOWS/"encoder"/(t+".npz")
    assert sha(src)==read(WINDOWS/"preflight.json")["tasks"][t]["sha256"]
    with receipt("policy",t) as z:
        np.testing.assert_array_equal(prefix(src,"ids",limit).ravel()[a+ix],z["ids"][ix])
        assert z["reveal"][inside(t,LEARN)].max()<z["times"][inside(t,CHECK)].min()
    return prefix(src,"train_y",limit).ravel()[a+ix].astype(int)


def pinned():
    lock=read(PARENT)
    for fname,h in lock["code"].items():
        assert sha(HOME.parent/"event_delta7"/fname)==h,fname
    for fname,h in lock["artifacts"].items():
        assert sha(PRIOR/fname)==h,fname
    for t in TASKS:
        assert sha(HISTORY/"pilot/reader"/(t+".json"))==lock["pilot"][t]
    assert tuple(lock["seeds"])==SEEDS
    return lock


def prediction(t):
    z=read(FREEZE)
    assert z["lock"]==sha(LOCK)
    path=OUT/"predictions"/(t+".npz")
    assert sha(path)==z["files"][t]
    with np.load(path,allow_pickle=False) as a:
        return dict(a)


def verify_score():
    meta=read(SCORE)
    assert meta["freeze"]==sha(FREEZE)
    for k,v in meta["outputs"].items():
        assert sha(SCORE.parent/k)==v
    return meta
