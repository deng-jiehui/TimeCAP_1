"""All-origin attribution of the repeated-evidence amendment. No forecast label access."""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
from functools import lru_cache
import numpy as np

import credit_correction as cc
import credit_read as reader
import quotation_history as qh
import initiative_report as route
import initiative_policy as ip
import delegate_report as original
import syntax_fallback as stats
from credit_correction import SEEDS, SEED, B, HOME, read, sha, digest, publish, table, utc, monotonic

EVALUATION = HOME / "evaluation.json"
BOUND = HOME / "assigned_memory.json"
COMPLETE = HOME / "complete.json"
EXISTING = (original.REAL,"actual")
DIRECT = tuple((g,"actual") for g in cc.WRITERS)
POLICIES = (ip.POSITIVE,*cc.WRITERS)
EPISODES = tuple((w,k) for w in ip.USERS for k in POLICIES)
ARMS = (qh.BASE, EXISTING, *DIRECT, *EPISODES)
EXTRA = ("custom","delegated","invalid","stopped","fallback","same_reading")


def contrasts():
    yield DIRECT[0],qh.BASE
    yield DIRECT[0],EXISTING
    yield DIRECT[0],DIRECT[1]
    yield DIRECT[1],qh.BASE
    for g in ip.USERS:
        for v in (qh.BASE,(g,ip.POSITIVE),(g,cc.RANDOM)):
            yield (g,cc.NO_REPEAT),v


@lru_cache(maxsize=2)
def choices(build=False):
    cc.setup()
    spec = dict(assignment=sha(ip.DECISIONS), revision=sha(cc.DATA), rule=sha(cc.PLAN),
        driver=sha(Path(__file__)), approach="Nearest query and ties held fixed; only update its sign.")
    if not BOUND.exists():
        assert build and not reader.LOCKED.exists()
        data = {(x["id"],x["route"]):x for x in cc.material()[3]}
        decisions = []
        for a in ip.assignments_(verify=True):
            if a["policy"] != ip.POSITIVE:
                continue
            row = data.get((a["neighbor"],a["proposal"]))
            if row is None:
                assert a["status"] in ("stop","invalid") and not a["neighbor"]
            else:
                assert row["raw"] == a["credit"] and row["end"] < a["cut"]
            for mode in POLICIES:
                v = a["credit"] if mode == ip.POSITIVE or row is None else row[mode]
                method = "author" if v > 0 else "stop" if a["status"]=="stop" else "auto"
                if mode==ip.POSITIVE:
                    assert method == a["action"]
                decisions.append(dict(id=a["id"],seed=a["seed"],arm=a["arm"],mode=mode,task=a["task"],
                    cut=a["cut"],neighbor=a["neighbor"],credit=v,action=method,requested=a["status"]))
        assert len(decisions)==len(EPISODES)*107*len(SEEDS)
        publish(BOUND,dict(spec=spec,choices=decisions,utc=utc()))
    result = read(BOUND)
    assert result["spec"] == spec
    return result["choices"]


def register(build=False):
    choices(build)
    spec = dict(code=sha(Path(__file__)), algorithm=sha(cc.PLAN), proposals=sha(BOUND), memory=sha(route.SIGNOFF),
        training=sha(cc.DATA), previous=sha(qh.SUMMARY), reader=sha(Path(reader.__file__)), inputs=sha(original.DONE),
        comparisons=[[list(l),list(r)] for l,r in contrasts()], groups=list(map(list,ARMS)), seeds=list(SEEDS),
        calendar=list(qh.er.LENGTHS), reps=qh.er.DRAWS, seed=SEED, primary="previously unseen excerpt",
        protocol="Training diagnostics only. Keep all assignments. For direct training and fixed nearest "
            "experience report the exact same quotation audit from the original ledger, and raw common "
            "verification. Compare the same exposure correction with the uncorrected approach, the matched "
            "sham and automatic. No model selection, prediction or target access. Intervals are unadjusted.")
    if not EVALUATION.exists():
        assert build and not reader.LOCKED.exists() and not COMPLETE.exists()
        publish(EVALUATION,dict(spec=spec,utc=utc()))
    assert read(EVALUATION)["spec"] == spec
    return spec


def refresh():
    earlier = qh.read_rows(route.SIGNOFF)
    by = {(x["id"],int(x["seed"]),x["arm"],x["mode"]):x for x in earlier}
    refs = {(i,b):x for (i,b,g,m),x in by.items() if (g,m)==qh.BASE}
    assert len(refs)==107*len(SEEDS)
    data = []
    def add(row, arm, mode, requested, custom):
        x = {k:row[k] for k in ("task","id","seed","i","article","passage","source","accepted")}
        x["arm"], x["mode"], x["seed"] = arm, mode, int(x["seed"])
        if isinstance(x["accepted"],bool):
            x["accepted"] = str(x["accepted"])
        base = refs[x["id"],x["seed"]]
        data.append(dict(x,custom=custom,invalid=requested=="invalid",stopped=requested=="stop",
              delegated=not custom and requested not in ("invalid","stop","automatic"),
              fallback=not x["article"],same_reading=bool(x["article"]) and x["article"]==base["article"]
                  and x["passage"]==base["passage"]))
    for x in refs.values():
        add(x,*qh.BASE,"automatic",False)
    for x in choices():
        i,b,g,m = x["id"],x["seed"],x["arm"],x["mode"]
        row = refs[i,b] if x["action"]=="auto" else by[i,b,g,route.ALWAYS]
        if m==ip.POSITIVE:
            assert all(row[k]==by[i,b,g,m][k] for k in ("article","passage","accepted","source"))
        add(row,g,m,x["requested"],x["action"]=="author")
    values = reader.answers(ip.JOBS)
    cache = {}
    with ip.expanded():
        for x in reader.allocate()[0]["records"]:
            g,seed = x["route"].rsplit("_",1)
            assert g in cc.WRITERS and int(seed) in SEEDS
            actual = ip.info(x,values)["accepted"]
            assert cache.setdefault(ip.identity(x),actual) == actual
            row = dict(x,seed=int(seed),article=x["uid"],passage=x["checksum"],accepted=actual)
            add(row,g,"actual",x["requested"],x["selected"]=="author")
    assert len(data)==107*len(SEEDS)*(len(ARMS)-1)
    proxy = SimpleNamespace(answers=lambda _:values,INPUTS=reader.PREPARED)
    with patch.multiple(qh,reader=proxy,chosen=lambda:data):
        found = qh.trace()
    def key(x):
        return x["id"],int(x["seed"]),x["arm"],x["mode"]
    boolean = qh.ITEMS
    # Confirm all unmodified selections against the historical quotation audit.
    old = {key(r):r for r in qh.read_rows(qh.SUMMARY)}
    meta = {key(r):r for r in data}
    for x in found:
        prior = old.get(key(x))
        if prior is not None:
            assert all(prior[k]==str(v) for k,v in x.items())
        x.update({k:meta[key(x)][k] for k in EXTRA})
    added = 0
    for x in qh.read_rows(original.DONE):
        if (x["arm"],x["mode"]) != EXISTING:
            continue
        y = old[key(x)]
        y = {k:(int(v) if k in ("seed","cut","i") else v=="True" if k in boolean else v)
             for k,v in y.items()}
        y.update({k:x[k]=="True" for k in EXTRA})
        found.append(y)
        added += 1
    assert added==321 and len(found)==len({key(x) for x in found})==107*len(SEEDS)*len(ARMS)
    return found


def analyze(rows,reps=qh.er.DRAWS):
    fields = qh.ITEMS+EXTRA
    def grid(values, allowed):
        with patch.multiple(qh, GROUPS=ARMS, ITEMS=fields):
            return qh.grid(values,allowed)
    def raw(values, allowed):
        loaded = grid(values,allowed)
        return {k:dict(v,accepted=v["raw_support"]) for k,v in loaded.items()}
    with patch.multiple(stats,OBS=fields,units=lambda:ARMS,comparisons=contrasts,tabulate=grid):
        means,tests = stats.summarize_(rows,[],reps)
        with patch.object(stats,"tabulate",raw):
            _, secondary = stats.summarize_(rows,[],reps)
    assert len(means) == len(ARMS)*len(qh.er.GROUPS)
    assert len(tests) == len(secondary) == len(list(contrasts()))*len(qh.er.GROUPS)*len(qh.er.LENGTHS)
    return means,tests+[dict(x,metric="raw_support") for x in secondary]


def report(verify=False):
    register()
    spec = dict(definition=sha(EVALUATION), actions=sha(reader.LOCKED), setup=sha(reader.PREPARED),
                archive=sha(qh.SUMMARY), verification=[sha(reader.answer_file(k)) for k in ip.JOBS])
    if verify:
        assert COMPLETE.exists()
    if not COMPLETE.exists():
        start = monotonic()
        rows = refresh()
        summary, differences = analyze(rows)
        files = {k:table(HOME/(k+".csv"),values) for k,values in
                        dict(outcomes=rows,metrics=summary,paired=differences).items()}
        publish(COMPLETE,dict(spec=spec,files=files,outcomes_used=False,utc=utc(),seconds=monotonic()-start))
    result = read(COMPLETE)
    assert result["spec"] == spec and result["outcomes_used"] is False
    for k,v in result["files"].items():
        assert sha(HOME/(k+".csv")) == v
    return result["utc"]


def test():
    rows = []
    for task,i in ip.queries(B):
        for b in SEEDS:
            for g,m in ARMS:
                r = dict.fromkeys(qh.ITEMS+EXTRA,False)
                r.update(task=task,i=i,seed=b,arm=g,mode=m,accepted=(g,m)==DIRECT[0],
                         previously_read=(g,m)==DIRECT[1],raw_support=(g,m)in DIRECT)
                rows.append(r)
    _, tests = analyze(rows,32)
    for r in tests:
        if r["arm"]==cc.NO_REPEAT and r["mode"]=="actual" and r["reference"]==cc.RANDOM:
            assert r["gain"] == float(r["metric"]=="accepted")
    return len(rows),len(tests)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("op",choices=("test","register","report","verify"))
    op = parser.parse_args().op
    with ip.locked_task("credit_report"):
        if op=="test":print(test())
        elif op=="register":print(len(register(True)["comparisons"]))
        else:print(report(op=="verify"))
