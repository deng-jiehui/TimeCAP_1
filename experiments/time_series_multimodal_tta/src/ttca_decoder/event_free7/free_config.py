"""Paths for a nested historical development replay. There is no endpoint stage."""
from pathlib import Path
from study_config import (ROOT, RUN as HISTORY, WINDOWS, HIST, SPEC, FITS, SOURCE, PAPER, SEED, SEEDS,
                          save_npz, utc, read, sha, digest, publish)
HERE=Path(__file__).resolve().parent
OUT=ROOT/"timecap_event_free7_qwen35_9b_h64_b2_tok48_s2022-26"
ARCH=OUT/"archive"
CACHE=Path("/disk/dengjiehui/.cache/timecap-research/fulltext_v1")
TASKS=tuple(SPEC)
DAY=86400
HOURS=336
BUDGET=2
PREFLIGHT=OUT/"baseline/complete.json"
INDEX=OUT/"archive/complete.json"
LOCK=OUT/"protocol.json"
FREEZE=OUT/"predictions/frozen.json"
SCORE=OUT/"assessment/complete.json"


def parts(t):
    n=FITS[t]["fit_reader"]
    a=3*n//5
    b=4*n//5
    assert n==FITS[t]["policy_start"]-1 and 2<a<b-1<n
    return a-1,range(a,b-1),range(b,n)


def pilot_times():
    src=HISTORY/"index/views.json"
    assert sha(src)==read(src.with_name("complete.json"))["files"][src.name]
    views=read(src)
    times={}
    for t in TASKS:
        _,cal,review=parts(t)
        all_times=views["fit/"+t]["times"]
        times[t]=[int(all_times[i]) for i in (*cal,*review)]
    return times
