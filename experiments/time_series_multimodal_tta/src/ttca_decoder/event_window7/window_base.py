"""Independent supplement to a frozen development design. Only the early training and calibration inputs."""
from pathlib import Path
import sys
WINDOW_CODE=Path(__file__).resolve().parent
sys.path.insert(1,str(WINDOW_CODE.parent/"event_fact7"))
from fact_base import *
from inventory import MANUAL,bank,doc,listing
from clock_query import phrase_at,MARK
from facts_plan import PLAN_SPECS,design,SCOPE
from screen import validate as validate_screen
from hashlib import sha256
from argparse import ArgumentParser
from unittest.mock import patch
from fcntl import flock,LOCK_EX,LOCK_NB

RESULTS=ROOT/"timecap_event_window7_qwen35_9b_h64_b2_tok48_s2022-26"
WORKSPACE=ARCHIVE.parent/"windows_v1"
PRESS=RESULTS/"announcements.json"
CATALOG=RESULTS/"inventory.json"
LOCKED=RESULTS/"plan.json"
FROZEN=RESULTS/"frozen/complete.json"
SCORES=RESULTS/"calibration/complete.json"
ANCHOR=RESULTS/"scope.json"
MEASURE=WORKSPACE/"records.json.gz"


def scope():
    pre=validate_screen()
    assert design()==sha(PLAN_SPECS) and pre["phases"]==SIZES
    keys={t:[phrase_at(t,"practice",i) for i in points(t,"practice")]for t in TASKS}
    requests={t:[v for v in words if v]for t,words in keys.items()}
    import re
    summary={t:dict(n=len(v),mentions_accumulation=sum(bool(re.search(r"\baccumulation\b",q,re.I)) for q in v),
       gdp=sum("gdp" in q.lower() for q in v),powell=sum("powell" in q.lower() for q in v),
       weekly=sum("week" in q.lower() for q in v))for t,v in requests.items()}
    data=dict(parent=sha(PLAN_SPECS),code=sha(Path(__file__)),queries=sha(MARK),training=digest(keys),
       historical=sealed_versions(),catalog=sha(MANUAL),needs=summary,seed=SEED,training_seeds=SEEDS,
       intervention="For interval-measurable data, construct the requested trailing window on demand under strict "
           "as-of and completeness checks. Compare a fixed-horizon automatic query, the same query with the "
           "agent window, and the actual free query. Supply identical economic releases and missing laboratory "
           "releases to all policies. Preserve previous forecasts. Single descriptive joint calibration only.",
       no_prior_scores=True,no_review=True)
    if not ANCHOR.exists():
        assert not COMPLETE.exists() and not SCORES.exists()
        publish(ANCHOR,dict(inputs=data,utc=utc()))
    assert digest(read(ANCHOR)["inputs"])==digest(data)
    return sha(ANCHOR)
