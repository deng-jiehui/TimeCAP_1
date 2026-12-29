"""Compare automatic vs trained delegation on historical news support. No forecast outcomes."""
import csv
import numpy as np
from collections import defaultdict
from pathlib import Path

import delegate_read as reader
import delegate_train as dt
import initiative_policy as ip
import syntax_fallback as rescue
import edition_report as er
from delegate_train import (HOME, DESIGN, SETUP, SEEDS, SEED, B, REAL, SHUFFLED, INITIAL, WRITERS,
    Path, digest, sha, read, publish, table, utc, patch, ArgumentParser, monotonic, Counter, new_tag)

EVALUATE = HOME/"evaluation.json"
DONE = HOME/"complete.json"
BASE, MATCH = "auto", "target"
ARMS = (BASE, MATCH, INITIAL, SHUFFLED, REAL)
PAIRS = ((REAL,BASE),(REAL,SHUFFLED),(REAL,INITIAL),(REAL,MATCH),
         (INITIAL,BASE),(SHUFFLED,BASE),(MATCH,BASE))
FIELDS = ("accepted","custom","invalid","fallback","delegated","stopped","unmatched","same_reading",
          "different_source","both_verified","agent_only","automatic_only","repeat_read")


def register(make=False):
    dt.layout()
    spec = dict(source=sha(Path(__file__)), reader=sha(Path(reader.__file__)), inputs=sha(DESIGN), pairs=sha(SETUP),
        judgments=sha(ip.STUDY), old=sha(rescue.PLAN_F), planned=list(ARMS), contrasts=list(map(list, PAIRS)),
        seed=SEED, seeds=list(SEEDS), observed=list(FIELDS), repeats=er.DRAWS, blocks=list(er.LENGTHS),
        outcome="Common question answered with a literal quote. Evaluate all assignments. No labels or new "
        "classification. Secondary descriptive contrasts, no selection. Original target with automatic "
        "syntax fallback is a historical comparison, with a different training objective and prompt. "
        "Main control is always automatic. Three training seeds, one deterministic untrained run. "
        "Time-block intervals are unadjusted. Count repeated articles within task, seed and writer.")
    if not EVALUATE.exists():
        assert make and not reader.FIXED.exists() and not DONE.exists()
        publish(EVALUATE,dict(spec=spec,utc=utc()))
    assert read(EVALUATE)["spec"] == spec
    return spec


def anchors():
    file = rescue.AREA/"outcomes.csv"
    assert sha(file) == read(rescue.DONE_F)["files"]["outcomes"]
    out = {}
    with file.open() as f:
        for r in csv.DictReader(f):
            g = r["arm"]
            if (g,r["mode"]) not in ((BASE,"assigned"),(MATCH,"retry")):
                continue
            b = int(r["seed"])
            for k in ("malformed","stopped","accepted","fallback"):
                assert r[k] in ("True","False")
            requested = "automatic" if g == BASE else "invalid" if r["malformed"] == "True" else (
                        "stop" if r["stopped"] == "True" else "search")
            out[r["id"],b,g] = dict(accepted=r["accepted"]=="True", task=r["task"], i=int(r["i"]),
               article=r["article"], passage=r["passage"], source=r["source"], requested=requested)
    assert len(out) == 107*len(SEEDS)*2
    return out


def observed():
    assert all(reader.filename(j).exists() for j in ip.JOBS)
    rows = anchors()
    plan = reader.allocate()[0]
    values = reader.answers(ip.JOBS)
    items = {(r["id"],r["route"]):r for r in plan["records"]}
    assert len(items) == len(plan["records"]) == 749
    evidence = {}
    with ip.expanded():
        for (uid,b,g),r in list(rows.items()):
            if g != BASE:
                continue
            for name in WRITERS:
                tag = name if name == INITIAL else new_tag(name,b)
                x = items[uid,tag]
                assert (x["task"],x["i"]) == (r["task"],r["i"])
                ident = ip.identity(x)
                if ident not in evidence:
                    evidence[ident] = ip.info(x,values)["accepted"]
                rows[uid,b,name] = dict(accepted=evidence[ident], task=x["task"], i=x["i"],
                    article=x["uid"], passage=x["checksum"], source=x["source"], requested=x["requested"])
    assert len(rows) == 107*len(SEEDS)*len(ARMS)
    result = []
    past = defaultdict(set)
    for (uid,b,g),v in sorted(rows.items(),key=lambda kv:kv[1]["i"]):
        a = rows[uid,b,BASE]
        request = v["requested"]
        flags = rescue.facts(v,a)
        if request in ("delegate","invalid","automatic"):
            assert all(v[k] == a[k] for k in ("accepted","article","passage","source"))
        k = b,g,v["task"]
        duplicate = bool(v["article"] and v["article"] in past[k])
        past[k].add(v["article"])
        if request == "stop":
            assert not v["article"] and not v["accepted"]
        assert not flags["same_reading"] or flags["same_verdict"]
        result.append(dict(**v,id=uid,seed=b,arm=g,mode="actual",custom=request=="search",
              invalid=request=="invalid",delegated=request=="delegate",fallback=not v["article"],
              stopped=request=="stop",unmatched=request=="search" and not v["article"],
              repeat_read=duplicate,**flags))
    return result


def cells():
    return tuple((g,"actual") for g in ARMS)


def contrasts():
    for left,right in PAIRS:
        yield (left,"actual"),(right,"actual")


def grid(rows, allowed):
    assert not allowed
    control = {(r["task"],r["arm"],r["i"],r["seed"]):r for r in rows}
    assert len(rows) == len(control) == len(ARMS)*107*len(SEEDS)
    matrix = {}
    for t in ip.TASKS:
        for name,mode in cells():
            choice = [control[t,name,i,s] for i in range(len(ip.phases(t,B))) for s in SEEDS]
            entry = {k:np.array([r[k] for r in choice],float).reshape(-1,len(SEEDS)) for k in FIELDS}
            assert np.array_equal(entry["accepted"],entry["agent_only"]+entry["both_verified"])
            assert np.array_equal(entry["both_verified"]+entry["automatic_only"],
                                  matrix.get((t,(BASE,mode)),entry)["accepted"])
            if name in WRITERS:
                assert np.all(entry["custom"]+entry["invalid"]+entry["delegated"]+entry["stopped"] == 1.)
            matrix[t,(name,mode)] = entry
    return matrix


def analyze(rows,reps=er.DRAWS):
    with patch.multiple(rescue,units=cells,comparisons=contrasts,tabulate=grid,OBS=FIELDS):
        summary, tests = rescue.summarize_(rows, [], reps)
    assert len(summary)==len(er.GROUPS)*len(ARMS)
    assert len(tests)==len(PAIRS)*len(er.LENGTHS)*len(er.GROUPS)
    return summary, tests


def test():
    rows = []
    for t,i in ip.queries(B):
        for b in SEEDS:
            for g in ARMS:
                accepted = g == REAL
                v = dict.fromkeys(FIELDS,False)
                v.update(arm=g,task=t,i=i,seed=b,custom=g in WRITERS,accepted=accepted,agent_only=accepted)
                rows.append(v)
    _, tests = analyze(rows,32)
    assert all(x["gain"] == float(x["arm"] == REAL) for x in tests)
    return len(tests)


def report(verify=False):
    register()
    spec = dict(protocol=sha(EVALUATE), actions=sha(reader.FIXED), inputs=sha(reader.INPUTS),
        answers={j:sha(reader.filename(j)) for j in ip.JOBS}, anchors=sha(rescue.DONE_F))
    if verify:
        assert DONE.exists()
    if not DONE.exists():
        start = monotonic()
        rows = observed()
        means, pairs = analyze(rows)
        ref = rescue.AREA/"metrics.csv"
        assert sha(ref) == read(rescue.DONE_F)["files"]["metrics"]
        with ref.open() as f:
            old = {(r["task"],r["arm"],r["mode"]):r for r in csv.DictReader(f)}
        for v in means:
            if v["arm"] in (BASE,MATCH):
                previous = old[v["task"],v["arm"],"assigned" if v["arm"]==BASE else "retry"]
                for k in ("accepted","agent_only","automatic_only","fallback","same_reading"):
                    np.testing.assert_allclose(v[k],float(previous[k]),atol=1.e-12,rtol=0)
        files = {k:table(HOME/(k+".csv"),content) for k, content in
                 dict(metrics=means,paired=pairs,outcomes=rows).items()}
        publish(DONE,dict(spec=spec,files=files,labels=False,seconds=monotonic()-start,utc=utc()))
    record = read(DONE)
    assert record["spec"] == spec and record["labels"] is False
    for k,v in record["files"].items():
        assert sha(HOME/(k+".csv")) == v
    return record["utc"]


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("stage",choices=("test","register","report","verify"))
    arg = cli.parse_args()
    with ip.locked_task("delegate_outcome"):
        if arg.stage == "test": print(test())
        elif arg.stage == "register": print(register(True)["planned"])
        else: print(report(arg.stage == "verify"))
