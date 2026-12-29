"""One descriptive, CPU-only audit of a finished historical evaluation. Never run a scorer."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic
import os
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"event_scope7"))
if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not __debug__:
    raise RuntimeError("Use run.sh with Python assertions, CPU only")
from scope_io import (TASKS, SEEDS, PRIOR, HISTORY, SCORE, FREEZE, MATERIAL, LOCK, OUT as PREVIOUS,
                      verify_files, csvrows, read, sha, table, utc, publish)
from score_scope import banks
from verify_scope import verify_table_means
from study_config import PAPER, WINDOWS
from observations_gap import describe
from changes_gap import explain

OUT = PREVIOUS.parent/"timecap_event_gap7_qwen35_9b_h64_b2_s2022-26"
DONE = OUT/"diagnosis/complete.json"
SEAL = "160ca04fc2af9dc9f48ad25b7fc991f88eb2b497279885f11b0aa9e57cea054f"
FILES = ("audit_gap.py", "observations_gap.py", "changes_gap.py", "requirements.txt", "run.sh")
ARMS = ("semantic", "base", "strong_auto", "scoped_auto", "scoped_equal",
        "scoped_first", "scoped_same", "scoped_masked", "scoped_active")


def parents():
    score = verify_files(SCORE)
    assert score["n"] == 256 and not score["endpoint_access"] and not score["selection"]
    assert score["predictions"] == sha(FREEZE) and score["materials"] == sha(MATERIAL)
    check = PRIOR/"paper/frozen.json"
    assert sha(check) == SEAL
    paper = read(check)
    assert paper["n"] == 1782 and len(set(paper["methods"])) == 79 and not paper["target_labels_loaded"]
    assert paper["lock"] == sha(PRIOR/"lock.json")
    assert len(paper["files"]) == len(TASKS)
    for name, value in paper["files"].items():
        # Only the prediction receipt and an opaque checksum. No endpoint values are decoded.
        receipt = check.parent/name
        assert sha(receipt) == value and sha(receipt.with_suffix(".npz")) == read(receipt)["data"]
    receipt = PRIOR/"assessment/complete.json"
    old = read(receipt)
    assert old["n"] == 1067 and old["blind"] == 1782 and old["endpoint_scores"] == 0
    select = PAPER/"select/results/complete.json"
    assert read(select)["targets"] == 1071 and read(select)["stage"] == "select"
    assert sha(select.parent/"metrics.csv") == read(select)["outputs"]["metrics.csv"]
    assert read(PRIOR/"prior.json")["grid"] == sha(PRIOR/"prior_grid.csv")
    return dict(protocol=sha(LOCK), predictions=sha(FREEZE), assessment=sha(SCORE),
                inputs=sha(MATERIAL), paper=SEAL, training=sha(receipt), select=sha(select),
                windows=sha(WINDOWS/"preflight.json"), setup=sha(PRIOR/"setup.json"),
                prior=sha(PRIOR/"prior.json"), vectors=sha(HISTORY/"features/complete.json"),
                code={f:sha(HERE/f) for f in FILES})


def coverage(cfg):
    archived = read(PRIOR/"setup.json")["stages"]
    total = read(WINDOWS/"preflight.json")["tasks"]
    final = {v["task"]:int(v["n"]) for v in csvrows(PAPER/"select/results/metrics.csv") if v["arm"]=="H"}
    rows = []
    for t in TASKS:
        a = cfg["parts"][t]
        b = archived["policy"][t]
        assert b["fit"] == a["fit"]["n"] + a["cal"]["n"] + a["check"]["n"] + 2
        assert b["n"] == b["fit"] + b["check"] + 1
        row = dict(task=t, pilot=a["pilot"], nested_fit=a["fit"]["n"], nested_cal=a["cal"]["n"],
                   assessed_inner=a["check"]["n"], reviewed_cal=b["check"],
                   assessed_cal=archived["cal"][t]["n"], previous_select=final[t],
                   gap_positions=a["gaps"]+2, train=int(total[t]["n_train"]))
        assert row["train"] == sum(x for k,x in row.items() if k not in ("task", "train"))
        rows.append(row)
    assert sum(r["train"] for r in rows) == 5339
    return rows


def reports(out):
    verify_table_means()
    m = csvrows(SCORE.parent/"metrics.csv")
    seeds = csvrows(SCORE.parent/"seeds.csv")
    for x in m:
        t = x["task"]
        if t == "equal7":
            assert not x["auroc"]
            continue
        auc = [y["auroc"] for y in seeds if y["task"] == t and y["arm"] == x["arm"]]
        assert len(auc) == len(SEEDS)
        if x["auroc"]:
            np.testing.assert_allclose([float(x["auroc"]),float(x["auroc_sd"])],
                [np.mean(list(map(float,auc))),np.std(list(map(float,auc)),ddof=1)], rtol=0, atol=1.e-12)
        else:
            assert not any(auc)
    out["metrics"] = [x for x in m if x["arm"] in ARMS]
    out["paired"] = [x for x in csvrows(SCORE.parent/"paired.csv") if x["left"] == "scoped_active"
                     and x["right"] in ARMS]
    assert len(out["paired"]) == (len(ARMS)-1) * 8 * 3
    out["prior_choice"] = csvrows(PRIOR/"prior_grid.csv")
    out["counts"] = csvrows(SCORE.parent/"counts.csv")


def distributions(out):
    get = lambda x: (x["id"], int(x["seed"]))
    follow = {get(x):x for x in out["follow"]}
    effects = {get(x):x for x in out["decisions"]}
    supply = {get(x):x for x in out["supply"]}
    assert set(effects) == set(supply) == set(map(get,out["first"])) and follow.keys() <= effects.keys()
    for key in effects:
        assert (key in follow) == (effects[key]["read"] == 2)
        if key in follow:
            assert follow[key]["accepted"] == effects[key]["follow_kept"]
    def summary(attribute, name, entries):
        def mean(k):
            x = [r[k] for r in entries if r[k] != ""]
            return np.mean(x) if x else ""
        keys = list(map(get, entries))
        seconds = [follow[k] for k in keys if k in follow]
        row = dict(attribute=attribute, value=name, decisions=len(entries), origins=len(set(k[0] for k in keys)),
                   entropy=mean("entropy"), top_margin=mean("margin"), summary_cosine=mean("history_cosine"),
                   jaccard=mean("history_jaccard"), can_follow=sum(x["can_follow"] for x in entries),
                   eligible_more=sum(supply[k]["other_incident"]>0 for k in keys),
                   option_more=sum(supply[k]["action_with_incident"]>0 for k in keys),
                   follows=len(seconds), new_codes=sum(e["additional_id"] for e in seconds),
                   repeated=sum(e["repeated_title"] for e in seconds), words=sum(e["words"] for e in seconds),
                   first_moves=sum(effects[k]["changed_first"] for k in keys),
                   second_moves=sum(effects[k]["changed_second"] for k in keys),
                   second_better=sum(effects[k]["second_gain"]>0 for k in keys),
                   second_worse=sum(effects[k]["second_gain"]<0 for k in keys))
        out["distribution"].append(row)
    summary("all","all",out["first"])
    for attribute in ("task","status","first_scope","relation","headline_only"):
        for value in sorted({x[attribute] for x in out["first"]}, key=str):
            entries = [x for x in out["first"] if x[attribute]==value]
            summary(attribute, value, entries)
    for t in (*TASKS,"pooled"):
        for stage, group in (("before",out["origins"]),("first",out["first"]),("follow",out["follow"])):
            for attr in {"before":("entropy","margin","eligible_documents"),"first":("history_cosine","history_jaccard"),
                         "follow":("first_cosine","words")}[stage]:
                x = [r[attr] for r in group if (t=="pooled" or r["task"]==t) and r[attr]!=""]
                if x:
                    out["quantiles"].append(dict(task=t, stage=stage, feature=attr, n=len(x), mean=np.mean(x),
                                             **dict(zip(("min","q25","median","q75","max"),
                                                        np.quantile(x, [0,.25,.50,.75,1]),strict=True))))
    totals = Counter()
    for x in out["counts"]:
        if x["plan"] == "active":
            totals.update({k:int(x[k]) for k in ("reads","accepted","exact_fallback","no_read","invalid_scores","missing")})
    assert totals["reads"] == sum(v["read"] for v in effects.values())
    assert totals["accepted"] == sum(v["kept"] for v in effects.values())
    assert totals["exact_fallback"] == sum(v["exact_return"] for v in effects.values())
    assert totals["no_read"] == sum(v["read"] == 0 for v in effects.values())
    assert not (totals["missing"] or totals["invalid_scores"])
    return dict(totals)


def run(command):
    start = monotonic()
    src = parents()
    if DONE.exists():
        meta = verify_files(DONE)
        assert src == meta["parents"]
        print("Verified", DONE.name, sha(DONE), meta["counts"])
        return
    if command != "audit":
        raise FileNotFoundError(DONE)
    cfg, bank = banks()
    out = describe(bank)
    out["partitions"] = coverage(cfg)
    reports(out)
    explain(bank, out)
    counts = distributions(out)
    tables = {name+".csv": table(DONE.parent/(name+".csv"), data) for name,data in out.items()}
    assert src == parents()
    publish(DONE, dict(utc=utc(), parents=src, files=tables, counts=counts, elapsed_seconds=monotonic()-start,
        scope="Post-assessment audit of recorded actions. No new predictor or variant evaluated.",
        seeds=SEEDS, generation=2026, model="Qwen3.5-9B cached", preserved_paper_methods=79,
        read_budget=2, window=64, block_lengths=cfg["blocks"], reps=cfg["reps"], new_score_calls=0,
        new_model_calls=0, endpoint_access=False, remaining_independent_train_periods=0, selection=False))
    print(DONE, counts, sha(DONE))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("audit","verify"))
    run(p.parse_args().action)
