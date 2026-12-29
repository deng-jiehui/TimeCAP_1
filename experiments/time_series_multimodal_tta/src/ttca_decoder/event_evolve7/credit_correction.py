"""Correct only rewards for already delivered evidence, plus a matched random amendment."""
import csv
from collections import Counter, defaultdict
from functools import lru_cache
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from argparse import ArgumentParser
from copy import deepcopy
import numpy as np

import training_exposure as old
import delegate_train as dt
import delegate_report as original
import initiative_policy as ip
import retrieval_train as train
import dated_fit as fitter
from delegate_train import sha, read, digest, publish, table, utc, monotonic, A, B, SEED, SEEDS

HOME = old.ROOT.parent / "repeated_credit"
PLAN = HOME / "protocol.json"
DATA = HOME / "setup.json"
TRAINED = HOME / "weights.json"
ISSUED = HOME / "queries.json"
STORAGE = dt.STORAGE.parent / "repeated_credit"
NO_REPEAT, RANDOM = "unused", "matched"
WRITERS = (NO_REPEAT, RANDOM)


@lru_cache(maxsize=2)
def design(create=False):
    old.inventory(True)
    spec = dict(source=sha(Path(__file__)), original=sha(dt.DESIGN), comparison=sha(dt.SETUP),
        historical=sha(old.FILE), from_timed_training=sha(ip.COHORT), training=dt.HYPER,
        model=dt.REVISION, temperature=0, top_p=1, token_limit=dt.LIMIT, seed=SEED, seeds=list(SEEDS),
        methods=list(WRITERS), unit="One first-period exploration reads all three custom proposals and "
         "the automatic request. Measure support only on exact quoted text absent from earlier delivered "
         "passages in that task. Earlier origins only. The current four readings are simultaneous.",
        trial="Relative to the original paired intervention, update preference signs on this earlier "
         "training corpus, retain ties in the log and omit them from the objective. Placebo moves exactly "
         "as many credits between the same signs within task, exploration route, original verification "
         "of both queries and visibility prefix. Fixed permutation, overlap allowed. Same training settings. "
         "Both comparisons use the original ranker and reader with no deduplication at search time.",
        assessment="Same 107 training origins, descriptive only. Before scoring new readings freeze all "
         "queries. Compare to reference, unmodified paired, and matched random change on both support and "
         "unseen quoted support. Use 20000 paired calendar block draws, widths 8/4/16 and exact majority "
         "tests. Recompute the old nearest-experience action only for the corrected and placebo cases, "
         "with the same fixed neighbor. No forecast outcomes. Do not use this to pick an arm.")
    if not PLAN.exists():
        assert create and not DATA.exists() and not TRAINED.exists()
        HOME.mkdir(exist_ok=True,parents=True)
        publish(PLAN,dict(spec=spec,utc=utc()))
    assert read(PLAN)["spec"] == spec
    return spec


def amend(rows, cutoff):
    groups = defaultdict(list)
    for j,r in enumerate(rows):
        visibility = tuple(d > int(r["end"]) for d in cutoff)
        groups[r["task"],r["route"],r["raw_query"],r["raw_auto"],visibility].append(j)
    output = [dict(r) for r in rows]
    for k,ix in sorted(groups.items()):
        assert len({rows[j]["raw"] for j in ix}) == 1
        rng = np.random.default_rng(int(digest([SEED,k[:4],[rows[j]["end"] for j in ix]])[:16],16))
        for a,b in zip(ix,rng.permutation(ix),strict=True):
            output[a][RANDOM] = rows[b]["exploration"]
            output[a][NO_REPEAT] = rows[a]["exploration"]
        assert Counter(output[j][RANDOM] for j in ix) == Counter(output[j][NO_REPEAT] for j in ix)
    return output


def histories():
    before = ip.feedback()
    slots = dt.inputs()[0]
    with (old.ROOT/"comparisons.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in ("raw","exploration","end"):
            r[k] = int(r[k])
    rows = amend(rows, sorted(set(x["cut"] for x in slots.values())))
    lookup = {(r["id"],r["route"]):r for r in rows}
    assert len(lookup) == len(rows) == 107*len(ip.COLD)
    result = {}
    for g in WRITERS:
        actions = deepcopy(before)
        for r in actions:
            entry = [lookup[r["id"],key] for key in ip.COLD]
            assert r["credit"] == [x["raw"] for x in entry]
            assert all(x["task"] == r["task"] and x["end"]==r["end"] for x in entry)
            r["credit"] = [x[g] for x in entry]
        result[g] = actions
    return result, rows


@lru_cache(maxsize=1)
def material():
    # Only credit changes. Build each method's causal sequence with the same original prompt.
    previous = dt.inputs()
    changes, rows = histories()
    configs, slots, extra = {}, {}, {}
    earlier = {digest(c["pairs"]) for c in dt.layout()[0].values()}
    groups = {}
    for g,history in changes.items():
        with patch.object(ip,"feedback",lambda:history):
            at, pools, jobs = dt.inputs.__wrapped__()
        for uid, v in at.items():
            oldslot = previous[0][uid]
            assert all(v[k] == oldslot[k] for k in ("task","i","prompt","cut","available"))
        slots[g] = at
        for key,value in jobs.items():
            if key in previous[2]:
                assert previous[2][key] == value
            else:
                assert extra.setdefault(key,value) == value
        groups[g] = pools
        for h,record in pools.items():
            entries = record["comparisons"]
            first = min(v["cut"] for v in at.values() if v["history"]==h)
            assert max(r["end"] for r in entries) < first
            pairs = [r["keys"] if r["paired"] > 0 else r["keys"][::-1] for r in entries]
            configs[g,h] = dict(pairs=pairs,count=len(pairs),first=first)
            assert digest(pairs) not in earlier
    assert len({digest(v["pairs"]) for v in configs.values()}) == len(configs)
    summaries = {}
    for uid, ref in previous[0].items():
        seen = [x for x in rows if x["end"] < ref["cut"]]
        key = digest([slots[g][uid]["history"] for g in WRITERS])[:16]
        for g in WRITERS:
            h = slots[g][uid]["history"]
            assert sum(r[g]!=0 for r in seen) == configs[g,h]["count"]
        assert Counter(r[NO_REPEAT] for r in seen) == Counter(r[RANDOM] for r in seen)
        summary = summaries.setdefault(key,dict(history=key,origins=0,positive=sum(r[NO_REPEAT]>0 for r in seen),
            negative=sum(r[NO_REPEAT]<0 for r in seen), changed=sum(r[NO_REPEAT]!=r["raw"] for r in seen),
            overlap=sum(r[NO_REPEAT]!=r["raw"] and r[RANDOM]!=r["raw"] for r in seen)))
        summary["origins"] += 1
    return (configs, previous[2], extra), slots, groups, rows, list(summaries.values())


@lru_cache(maxsize=2)
def setup(make=False):
    design(make)
    pack, slots, groups, rows, summaries = material()
    spec = dict(policy=sha(PLAN), data=groups, available=slots, cache=sha(dt.HOME/"features.json"),
                old=digest(pack[1]), new=digest(pack[2]), activations_reused=len(pack[1]), extra=len(pack[2]))
    if not DATA.exists():
        assert make and not TRAINED.exists()
        files = {k:table(HOME/(k+".csv"),v) for k,v in dict(amendments=rows,history=summaries).items()}
        publish(DATA,dict(spec=spec,files=files,utc=utc()))
    saved = read(DATA)
    assert spec == saved["spec"]
    for k,v in saved["files"].items():
        assert sha(HOME/(k+".csv")) == v
    return pack


def model_path(g,h,b):
    assert g in WRITERS and b in SEEDS
    return HOME/"models"/f"{g}_{h}_r{dt.RANK}_lr2e4_b{dt.BATCH}_s{b}.pt"


def key(phase):
    assert phase == A
    return dict(method=sha(PLAN),setup=sha(DATA))


def cached(net, jobs, extra):
    fitter.verify_encoded(dt.STORAGE/"activations",dt.HOME/"features.json")
    values = dt.cached(net,jobs,{})
    assert not set(values).intersection(extra)
    if extra:
        with patch.multiple(train, FEATURE_DIR=STORAGE/"activations", feature_key=key, weights_ready=lambda _:TRAINED):
            values.update(train.capture_saved(net,A,extra))
    return values


@contextmanager
def training():
    items = setup()
    with patch.multiple(fitter,WEIGHTSET=TRAINED,CALRUN=HOME,MODELS_=HOME/"models",sequence_key=key,
        date_ckpt=model_path,credit_sets=lambda:items,cache_=cached,verify_dated=fitter.verify_dated.__wrapped__):
        yield


@lru_cache(maxsize=1)
def loaded():
    assert TRAINED.exists()
    with training():
        return fitter.verify_dated()


def learn(physical):
    # USTC RTX 3090 physical 0/1 -> logical 2/3 only, checked again by fit_dated before loading.
    if not TRAINED.exists():
        with training():
            fitter.fit_dated(physical)
    return loaded()


def generate(g,physical=None,verify=False):
    assert g in WRITERS
    loaded()
    items, slots, *_ = material()
    active = (slots[g],None,None)
    # The first period feedback differs. No modification to query prompts, readers, or existing weights.
    with patch.multiple(dt,HOME=HOME,WEIGHTS=TRAINED,SETUP=DATA,WRITERS=WRITERS,checkpoint=model_path,
                        inputs=lambda:active,layout=lambda:items,loaded=loaded):
        return dt.write_group(g,physical,verify)


@lru_cache(maxsize=2)
def written(make=False):
    rows = [r for g in WRITERS for r in generate(g,verify=True)]
    assert len(rows) == len({(r["id"],r["tag"]) for r in rows}) == 642
    spec = dict(weights=sha(TRAINED),sources={g:sha(HOME/(g+"_leads.json")) for g in WRITERS},records=digest(rows))
    if not ISSUED.exists():
        assert make
        publish(ISSUED,dict(spec=spec,utc=utc()))
    assert read(ISSUED)["spec"] == spec
    return rows


def test():
    cases = [dict(task="a",route="x",end=j,raw=1,exploration=0 if j in (0,4) else 1,
                  raw_query=True,raw_auto=False) for j in range(6)]
    items = amend(cases,[3,7])
    assert all(sum(x[RANDOM] for x in part) == 2 for part in (items[:3],items[3:]))
    assert amend(cases[:3],[3]) == amend(cases,[3])[:3]
    pack, _, _, _, summary = material()
    return summary,len(pack[2])


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("op",choices=("test","register","fit","check",*WRITERS,"verify"))
    parser.add_argument("--physical",type=int,choices=(0,1))
    arg = parser.parse_args()
    with ip.locked_task("credit_"+(arg.op if arg.op in WRITERS else "setup")):
        if arg.op=="test":print(test())
        elif arg.op=="register":print(len(setup(True)[0]),(HOME/"history.csv").read_text())
        elif arg.op=="fit":print(len(learn(arg.physical)["metadata"]))
        elif arg.op=="check":print(len(loaded()["metadata"]))
        elif arg.op=="verify":print(len(written(True)))
        else:print(Counter(x["status"] for x in generate(arg.op,arg.physical)))
