"""Label-free synthetic mechanism checks; no study cases or model calls."""
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
import os
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not __debug__:
    raise RuntimeError("Use run.sh with assertions, CPU only")
sys.path.insert(1, str(HERE.parent/"event_scope7"))
from scope_io import table, read, sha, publish, utc, verify_files
from audit_gap import OUT, DONE
from gap_rule import Task, Claim, Catalog, plan, follow

CHECK = OUT/"checks/complete.json"


def synthetic():
    instant = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp())
    task = Task("zone_A", instant, instant, instant+86400,
                (("forecast", "percent"), ("arrival_time", "minutes")))
    background = Claim("zone_A","forecast","percent",35, instant, instant+86400, instant-3600,
                       "issuance_1",frozenset(["numeric_source"]))
    lead = replace(background, lineage=frozenset(["numeric_source","bulletin_editor"]))
    known = (background, lead)
    cap = Catalog("zone_A","arrival_time","minutes",frozenset(["radar"]),instant-7200)
    new = Claim("zone_A","arrival_time","minutes",90,instant+5400,instant+10800,instant-1800,
                "radar_1",cap.lineage)
    req = plan(task, known, (cap,))
    assert req is not None and req.source == cap
    assert plan(task, known, ()) is None
    assert plan(task, known, (replace(cap, lineage=background.lineage),)) is None
    assert plan(task, known, (replace(cap, known_at=instant),)) is None
    assert plan(task, known, (replace(cap, subject="zone_B"),)) is None
    assert plan(task, (replace(lead, lineage=frozenset()),), (cap,)) is None
    try:
        plan(task, (replace(lead, available=instant),), (cap,))
    except ValueError:
        pass
    else:
        raise AssertionError("future information in the request")
    # Fixed inputs across the paired cases. Nothing below changes the decision before the read.
    up, down = [0.,3.,1.,-1.], [3.,0.,1.,-1.]
    delta = [-.12,.12]
    baseline = np.array([.65,.35])
    result = []
    def check(case, claim, expected, logits=up, effect=delta, request=req, p=baseline, offsets=None, sign=0):
        before = p.copy()
        b = np.zeros_like(p) if offsets is None else offsets
        w = np.ones_like(p)
        old = int((b+w*before).argmax())
        post, pred, why = follow(p,b,w,request,claim,logits,effect)
        assert why == expected, (case, why, expected)
        assert np.isfinite(post).all() and (post>0).all() and abs(post.sum()-1) < 1e-12
        assert before.tobytes() == p.tobytes()
        same = post.tobytes() == before.tobytes()
        if sign:
            assert not same and np.sign(post[-1]-before[-1]) == sign
            assert np.ptp(np.log(post/before)) <= np.exp(-(instant-claim.available)/3600/48)+1.e-12
        else:
            assert same
        assert pred == old, "these synthetic inputs should not force a class flip"
        result.append(dict(case=case, query=request.source.measurement if request else "stop",
            cutoff=instant, p=before.tolist(), post=post.tolist(), old=old, decision=pred,
            exact=int(same), reason=why))
    check("repeat", lead, "same_incident")
    check("same_fact_new_id", replace(lead,event="syndicated",lineage=cap.lineage), "known_measurement")
    check("same_incident_new_field", replace(new,event=lead.event), "same_incident")
    check("same_upstream",replace(new,lineage=cap.lineage | background.lineage),"shared_origin")
    check("missing_origin",replace(new,lineage=frozenset()),"unverified")
    check("conflicting_provenance",replace(new,lineage=frozenset(["other"])),"unconfirmed_origin")
    check("unverified",replace(new,verified=False),"unverified")
    check("wrong_region",replace(new,subject="zone_B"),"wrong_subject")
    check("past_only",replace(new,start=instant-600,end=instant),"wrong_window")
    check("later_window",replace(new,start=task.end,end=task.end+1),"wrong_window")
    check("published_at_cutoff",replace(new,available=instant),"unavailable")
    check("outside_archive",replace(new,available=instant-336*3600-1),"outside_archive")
    check("different_fact",replace(new,measurement="unrequested"),"wrong_field")
    check("different_unit",replace(new,unit="seconds"),"wrong_field")
    check("absent_value",replace(new,value=np.nan),"missing_value")
    check("empty",None,"no_result")
    check("covered",None,"no_independent_gap",request=plan(task,(*known,new),(cap,)))
    check("unrelated",new,"unsupported_direction",logits=[0,1,0,2])
    check("ambiguous",new,"unsupported_direction",logits=[0,1,2,0])
    check("tie",new,"unsupported_direction",logits=[1,1,0,0])
    check("contradiction",new,"unsupported_direction",logits=down)
    check("zero",new,"unsupported_direction",effect=[0,0])
    check("malformed",new,"invalid_signal",logits=["missing"])
    check("missing_score",new,"invalid_signal",logits=[0,1,np.nan,0])
    check("retain_rolling_decision",lead,"same_incident",offsets=np.array([0.,.45]))
    check("new_in_window",new,"bounded_update",sign=1)
    check("new_lower",replace(new,value=960),"bounded_update",logits=down,effect=[.12,-.12],sign=-1)
    check("three_way",new,"bounded_update",p=np.array([.2,.6,.2]),effect=[-.12,0,.12],sign=1)
    check("capped_large_proposal",new,"bounded_update",p=np.array([.9,.1]),effect=[-80,80],sign=1)
    return result


def main():
    start = monotonic()
    verify_files(DONE)
    source = dict(diagnosis=sha(DONE), rule=sha(HERE/"gap_rule.py"), test=sha(Path(__file__)),
                  parent=sha(HERE.parent/"event_gate7/evidence_bound.py"))
    checks = synthetic()
    path = CHECK.parent/"synthetic.csv"
    if CHECK.exists():
        report = verify_files(CHECK)
        assert report["source"] == source and len(checks) == report["n"]
        print("Verified",len(checks),"synthetic checks")
        return
    digest = table(path,checks)
    publish(CHECK,dict(utc=utc(),source=source,files={path.name:digest},n=len(checks),
        exact=sum(q["exact"] for q in checks), seconds=monotonic()-start, model_calls=0,
        rules="Only a new, independent, aligned measurement of an unresolved field may change raw p",
        synthetic_only=True, scored=False, labels=False, deployment=False))
    print("Passed",len(checks),"synthetic checks",sha(CHECK))


if __name__ == "__main__":
    main()
