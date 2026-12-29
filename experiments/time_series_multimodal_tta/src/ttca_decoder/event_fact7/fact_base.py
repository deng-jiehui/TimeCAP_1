"""Event facts in the early training period. Only IDs from practice and calibration are exposed."""
from pathlib import Path
import sys
CODE_DIR=Path(__file__).resolve().parent
sys.path.insert(1,str(CODE_DIR.parent/"event_release7"))
from frame import (state,locations,qualified,SCREEN_RELEASE,parts,SPEC,SEED,SEEDS,TASKS,
                   ARCHIVE,ROOT,read,sha,digest,utc,publish,save_npz,DAY,stamp,OUT,RUN,load)
from records import surface,dated,card,check,PLACES,values,readouts,CLOCK
from functools import lru_cache
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
from time import monotonic
from scores import table
from collect_bodies import save
import numpy as np
import json,gzip,re

FACTS=ROOT/"timecap_event_fact7_qwen35_9b_h64_b2_tok48_s2022-26"
COLD=ARCHIVE.parent/"facts_v1"
STAGES=("practice","cal")
SIZES={"practice":272,"cal":221}
MANIFEST=FACTS/"plan.json"
FORECAST=FACTS/"predictions/complete.json"
COMPLETE=FACTS/"calibration/complete.json"


def points(t,phase):
    if phase not in STAGES:raise ValueError(phase)
    ix=locations(t,phase)
    assert max(ix)<parts(t)[1].stop
    return [int(i) for i in ix]


@lru_cache(maxsize=None)
def view(t):
    # Always stop before the 231 and 375 dates. No labels or prior review decisions are returned.
    z=load(t)
    n=parts(t)[1].stop
    features={k:z[k][:n] for k in ("ids","dates","times","end","summary")}
    features.update({k:z[k][:,:n] for k in ("p","pred","off","slope")},fields=z["fields"])
    assert len(features["times"])==n and max(points(t,"cal"))==n-1
    assert np.isfinite(features["p"][:,points(t,"cal")]).all()
    return features


def sealed_versions():
    return {name:sha(f) for name,f in (("earlier",OUT/"assessment/complete.json"),
            ("later",RUN/"comparison/complete.json"),("controls",SCREEN_RELEASE))}


def code_hash(*names):
    return {n:sha(CODE_DIR/(n+".py")) for n in names}
