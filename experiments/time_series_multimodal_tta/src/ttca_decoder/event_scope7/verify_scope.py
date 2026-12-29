"""Post-freeze descriptive audit. The excerpt review has no connection to model inputs."""
from collections import Counter
from pathlib import Path
from time import monotonic
import numpy as np

from scope_io import (HERE, TASKS, SEEDS, LOCK, AUDIT, OUT, SCORE, FREEZE, MATERIAL, docs, read, sha, utc,
                      publish, table, verify_files, csvrows)
from issue_scope import ARMS, BEFORE, AFTER, ACTIONS
from score_scope import banks

NOTES = HERE/"excerpt_review.csv"
RESULT = OUT/"review/complete.json"
REVIEWED = "unrelated_unspecified_cause"


def audit_codes(index):
    notes = csvrows(NOTES)
    coded = {(x["task"],int(x["doc"])):x["diagnostic"] for x in notes}
    assert len(coded)==len(notes)
    for v in notes:
        assert v["uid"]==index[int(v["doc"])]["uid"]
        assert v["diagnostic"] in ("other_object","title_or_schedule","unresolved")
    evidence=[x for x in csvrows(AUDIT.parent/"reads.csv") if x["plan"] in ("active","equal")]
    assert set(coded)=={(v["task"],int(v["doc"])) for v in evidence if v["category"]==REVIEWED}
    for v in evidence:
        v["code"] = coded[v["task"],int(v["doc"])] if v["category"]==REVIEWED else v["category"]
    breakdown=[]
    for plan in ("active","equal"):
        for only in (False,True):
            rows=[x for x in evidence if x["plan"]==plan and (not only or int(x["exclusive"]))]
            reject=sum(int(x["rejected"]) for x in rows)
            for k in sorted({v["code"] for v in rows}):
                group=[v for v in rows if v["code"]==k]
                breakdown.append(dict(plan=plan,exclusive=only,code=k,reads=len(rows),rejected=reject,
                    n=len(group),unique_task_docs=len(set((v["task"],v["doc"]) for v in group)),
                    pct_rejected=100*len(group)/reject if k!="accepted" else "",
                    fresh=sum(int(x["fresh"]) for x in group), second=sum(x["slot"]=="2" for x in group)))
    assert sum(x["n"] for x in breakdown if x["plan"]=="active" and not x["exclusive"])==2933
    active=[v for v in evidence if v["plan"]=="active"]
    by_feature={
        "past":lambda x:x["past"]=="1", "outside":lambda x:x["outside"]=="1",
        "fresh_past":lambda x:x["fresh_past"]=="1",
        "fresh_past_outside":lambda x:x["fresh_past_outside"]=="1",
        "overlap":lambda x:x["overlap"]=="1", "unspecified_time":lambda x:x["unspecified"]=="1",
        "second":lambda x:x["slot"]=="2","all":lambda x:True}
    effect=[]
    for status in ("accepted","rejected"):
        for tag,filter_fn in by_feature.items():
            group=[x for x in active if x[status]=="1" and filter_fn(x)]
            sums={k:sum(int(x[k]) for x in group) for k in
                  ("prob_same","better","worse","fix","harm","old_better","old_worse","old_fix","old_harm")}
            effect.append(dict(status=status,attribute=tag,n=len(group),
                          unique_origins=len(set((x["task"],x["id"]) for x in group)),
                          brier_gain=sum(float(x["gain"]) for x in group),**sums))
    return breakdown,effect


def verify_table_means():
    metrics = {(q["task"],q["arm"]):q for q in csvrows(SCORE.parent/"metrics.csv")}
    pairs = csvrows(SCORE.parent/"paired.csv")
    seeds = {(q["task"],q["arm"],int(q["seed"])):q for q in csvrows(SCORE.parent/"seeds.csv")}
    for arm in ARMS:
        for label in ("f1","kappa","ba","accuracy","brier"):
            raw = np.array([[float(seeds[t,arm,s][label]) for s in SEEDS] for t in TASKS])
            for t,row in zip((*TASKS,"equal7"),(*raw,raw.mean(0)),strict=True):
                x=metrics[t,arm]
                np.testing.assert_allclose([row.mean(),row.std(ddof=1)],[float(x[label]),float(x[label+"_sd"])],
                                            rtol=0,atol=1.e-12)
    for x in pairs:
        t=x["task"]
        observed=float(metrics[t,x["left"]]["f1"])-float(metrics[t,x["right"]]["f1"])
        assert abs(observed-float(x["f1"]))<1.e-12 and int(x["f1_valid"])==20000


def differences(bank):
    logs=[]; ledger=[]
    for t,(a,z) in bank.items():
        def index(name):
            return ARMS.index(name)
        active = index(AFTER[0])
        for name in ("base","semantic","strong_auto",*BEFORE,*AFTER[1:]):
            ref = index(name)
            delta=np.max(np.abs(z["p"][active]-z["p"][ref]),axis=-1)
            unequal=delta>1.e-10
            pred=z["pred"][active]!=z["pred"][ref]
            logs.append(dict(task=t,other=name,n=len(z["ids"]),draws=delta.size,
                        distinct_prob=int(unequal.sum()),prob_origins=int(unequal.any(0).sum()),
                        distinct_class=int(pred.sum()),class_origins=int(pred.any(0).sum()),
                        max_change=delta.max()))
            if name not in ("base","bounded_active","scoped_equal","scoped_masked"):
                continue
            for s,i in zip(*np.nonzero(pred | (unequal if name.startswith("scoped_") else False)),strict=True):
                ledger.append(dict(task=t,id=z["ids"][i],date=z["dates"][i],seed=SEEDS[s],other=name,
                      prior=z["p"][index("base"),s,i].tolist(),active=z["p"][active,s,i].tolist(),
                      reference=z["p"][ref,s,i].tolist(),class_diff=bool(pred[s,i]),
                      docs=a["documents"][0,s,i].tolist(),ages=a["age"][0,s,i].tolist(),
                      scope=z["scope"][0,s,i].tolist()))
    return logs,ledger


def main():
    start=monotonic()
    cfg,bank=banks()
    check=verify_files(SCORE)
    assert not check["endpoint_access"] and check["predictions"]==sha(FREEZE)
    assert check["materials"]==sha(MATERIAL) and cfg["selection"] is False
    assert NOTES.name not in read(LOCK)["source"]["code"]
    source=dict(assessment=sha(SCORE),codes=sha(NOTES),audit=sha(AUDIT),code=sha(Path(__file__)))
    verify_table_means()
    if RESULT.exists():
        assert verify_files(RESULT)["source"]==source
        print("Verified prior audit, both seals and signed assessment tables",sha(RESULT))
        return
    breakdown, effects=audit_codes(docs())
    logs, ledger=differences(bank)
    outputs=dict(reasons=breakdown,consequences=effects,matched=logs,changes=ledger)
    files={k+".csv":table(RESULT.parent/(k+".csv"),rows) for k,rows in outputs.items()}
    publish(RESULT,dict(files=files,source=source,utc=utc(),seconds=monotonic()-start,
             scope="Post-assessment description of excerpts, not independent annotation or a model feature."))
    for x in breakdown:
        if x["plan"]=="active" and not x["exclusive"]:
            print(x["code"],x["n"],x["pct_rejected"])


if __name__=="__main__":
    main()
