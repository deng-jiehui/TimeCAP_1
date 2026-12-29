"""Qwen3.5-9B issues plain counterevidence queries. Reuse every overlapping calibration prediction."""
from local_history import *
from encode_changes import QUERIES
from argparse import ArgumentParser
from unittest.mock import patch
from act import target as original
import act,action_counter

RUNNER=sha(Path(__file__))


def request_file(t,phase):
    if phase=="cal":return original("counter","dev",t)
    assert phase in ("practice","later")
    return QUERIES/phase/"dev"/(t+".json")


def prompts(t,phase):
    assert phase in PHASES
    if phase=="later":assert FROZEN.exists() and not SUMMARY.exists()
    with patch.multiple(action_counter,load=state,rows=lambda t,unused:locations(t,phase),neighbors=neighbors):
        return action_counter.actions(t,"dev")


def signature(name,split,records):
    return dict(mode=name,providers=sha(SCREEN_RELEASE),query=sha(HERE/"action_counter.py"),
          runner=RUNNER,history=sha(CODE/"local_history.py"),phase=sha(FROZEN) if name=="later" else "training",
          model=act.REVISION,records=digest(records),seed=SEED,temperature=0,top_p=1,max_tokens=act.LIMIT,
          system=digest(act.SYSTEM))


def verify_queries(t,phase):
    records=prompts(t,phase)
    if phase=="cal":return act.cached("counter","dev",t,records)
    with patch.multiple(act,QUERY=QUERIES,provenance=signature):
        return act.cached(phase,"dev",t,records)


@lru_cache(maxsize=30)
def requests(t,phase):
    raw=read(request_file(t,phase))
    rows=raw["rows"]
    if phase=="cal":assert sha(request_file(t,phase))==read(LOCK)["provenance"]["dev_actions"]["counter"][t]
    else:assert raw["config"]["runner"]==RUNNER
    assert [v["i"] for v in rows]==list(locations(t,phase))
    return {r["i"]:r for r in rows}


def question(t,i,phase):
    item=requests(t,phase)[i]
    assert item["id"]==state(t)["ids"][i]
    return item["query"] if item["status"]=="search" else ""


def generate(phase,physical):
    activate()
    if phase=="cal":
        for t in TASKS:print(utc(),t,len(verify_queries(t,phase)),"previous signatures valid",flush=True)
        return
    assert physical in (0,1)
    if phase=="practice":assert not FROZEN.exists()
    else:assert FROZEN.exists() and not SUMMARY.exists()
    # Model() validates CUDA 2/3 respectively against the actual physical RTX 3090 and UUID.
    with patch.multiple(act,QUERY=QUERIES,plan=lambda name,split,t:prompts(t,name),provenance=signature):
        act.execute(phase,"dev",TASKS,physical)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("phase",choices=PHASES)
    p.add_argument("--physical",type=int,choices=(0,1))
    a=p.parse_args()
    generate(a.phase,a.physical)
