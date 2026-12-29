"""Trace literal evidence already present in this stream. Descriptive, no changes to the policy."""
import csv
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache
from argparse import ArgumentParser
from unittest.mock import patch

import numpy as np
import initiative_policy as ip
import initiative_report as routing
import delegate_read as reader
import delegate_report as delegate
import syntax_fallback as statistics
import edition_report as er
from delegate_train import SEEDS, B, read, sha, digest, publish, table, utc, monotonic

HOME = ip.NEUTRAL / "quotation_history"
SUMMARY = HOME / "complete.json"
BASE = ("auto", "automatic")
DIRECT = tuple((g, "actual") for g in delegate.WRITERS)
GROUPS = (*routing.CELLS_, *DIRECT)
ITEMS = ("accepted", "raw_support", "previously_read", "previously_cited",
         "new_only", "auto_only", "old_only", "old_auto_only")


def paired():
    for arm in GROUPS:
        if arm != BASE:
            yield arm, BASE
    yield DIRECT[0], DIRECT[1]
    yield DIRECT[0], DIRECT[2]
    for writer in ip.USERS:
        yield (writer,ip.POSITIVE), (writer,ip.REVERSE)


def read_rows(stamp):
    record = read(stamp)
    path = stamp.parent / "outcomes.csv"
    assert sha(path) == record["files"]["outcomes"]
    with path.open() as stream:
        return list(csv.DictReader(stream))


def chosen():
    deployed = read_rows(routing.SIGNOFF)
    for r in read_rows(delegate.DONE):
        if r["arm"] in delegate.WRITERS:
            deployed.append(r)
    assert len(deployed) == len(GROUPS)*107*len(SEEDS)
    return deployed



def previous_hit(excerpt, seen, citations):
    if not excerpt:
        return False, False
    old = any(excerpt in s for s in seen)
    duplicate = excerpt in citations
    assert old or not duplicate
    return old, duplicate


def trace():
    assert delegate.DONE.exists() and routing.SIGNOFF.exists()
    bank = reader.answers(ip.JOBS)
    known = {}
    for group,key in ((ip.read(ip.ASSIGNMENT)["records"],"objective_keys"),
                      (ip.read(reader.INPUTS)["records"],"keys")):
        for row in group:
            tag = ip.identity(row)
            fields = (row["slot"], row[key], row["cut"])
            assert known.setdefault(tag, fields) == fields
    @lru_cache(maxsize=None)
    def inspect(uid,article,passage):
        slot, keys, cut = known[uid,article,passage]
        if not article:
            assert not keys
            return "", "", cut
        excerpt = ip.surface(bank[keys["quote"]].strip(' \n\t"\x60“”'))
        assert slot >= 0
        body = ip.passage("",article,slot)[0]
        assert digest(body) == passage
        return ip.surface(body), excerpt, cut
    history = defaultdict(list)
    quotes = defaultdict(set)
    records = []
    # Each writer and seed starts empty at the first origin of this historical segment.
    with ip.expanded():
        for r in sorted(chosen(),key=lambda q:int(q["i"])):
            t, b = r["task"], int(r["seed"])
            k = t,b,r["arm"],r["mode"]
            uid = r["id"]
            body, excerpt, cut = inspect(uid,r["article"],r["passage"])
            assert int(ip.data(t,B)["times"][int(r["i"])]) == cut
            accepted = r["accepted"] == "True"
            if accepted:
                assert len(excerpt.split()) >= 4 and excerpt in body
            else:
                excerpt = ""
            prior, duplicate = previous_hit(excerpt,history[k],quotes[k])
            assert len(history[k]) == int(r["i"])
            history[k].append(body)
            if accepted:
                quotes[k].add(excerpt)
            records.append(dict(task=t,i=int(r["i"]),cut=cut,id=uid,seed=b,arm=r["arm"],mode=r["mode"],
                 article=r["article"],passage=r["passage"],source=r["source"],excerpt=digest(excerpt) if excerpt else "",
                 raw_support=accepted,previously_read=prior,previously_cited=duplicate,accepted=accepted and not prior))
    baseline = {(r["id"],r["seed"]):r for r in records if (r["arm"],r["mode"]) == BASE}
    assert len(baseline) == 107*len(SEEDS)
    for r in records:
        a = baseline[r["id"],r["seed"]]
        r.update(new_only=r["accepted"] and not a["accepted"], auto_only=a["accepted"] and not r["accepted"],
                 old_only=r["raw_support"] and not a["raw_support"],
                 old_auto_only=a["raw_support"] and not r["raw_support"])
    return records


def grid(rows, eligibility):
    assert not eligibility
    source = {(r["task"],r["i"],r["arm"],r["mode"],r["seed"]):r for r in rows}
    assert len(source) == len(rows) == len(GROUPS)*107*len(SEEDS)
    groups = {}
    for t in ip.TASKS:
        for arm in GROUPS:
            values = [source[t,i,*arm,b] for i in range(len(ip.phases(t,B))) for b in SEEDS]
            u = {k:np.array([r[k] for r in values],float).reshape(-1,len(SEEDS)) for k in ITEMS}
            assert np.array_equal(u["raw_support"],u["previously_read"]+u["accepted"])
            assert np.all(u["previously_read"] >= u["previously_cited"])
            groups[t,arm] = u
    return groups


def report(verify=False):
    spec = dict(version=sha(Path(__file__)), memory=sha(routing.SIGNOFF), direct=sha(delegate.DONE),
        expanded=sha(ip.ISSUES), first=sha(ip.ASSIGNMENT), second=sha(reader.INPUTS), seeds=list(SEEDS),
        draws=er.DRAWS, blocks=list(er.LENGTHS), seed=ip.SEED, outcomes=False, tuning=False,
        audit="Post hoc exposure check. Begin with an empty history on the second training period. Count a "
          "previously supported quotation only if the exact whitespace-normalized string had not already "
          "appeared anywhere in a previously delivered body for that task, author, policy and seed. Keep "
          "previously read passages even when not verified. Repeat symmetrically for the automated query. "
          "Pair on all dates using the original calendar blocks, descriptive intervals only. No semantic "
          "deduplication, independence, prediction claim or new model decisions.")
    if verify:
        assert SUMMARY.exists()
    if not SUMMARY.exists():
        start = monotonic()
        rows = trace()
        with patch.multiple(statistics, units=lambda:GROUPS, comparisons=paired, OBS=ITEMS, tabulate=grid):
            m, p = statistics.summarize_(rows, [], er.DRAWS)
        assert len(m) == len(GROUPS)*len(er.GROUPS)
        assert len(p) == len(tuple(paired()))*len(er.GROUPS)*len(er.LENGTHS)
        HOME.mkdir(exist_ok=True,parents=True)
        hashes = {k:table(HOME/(k+".csv"),v) for k,v in dict(metrics=m,paired=p,outcomes=rows).items()}
        publish(SUMMARY, dict(spec=spec, files=hashes, seconds=monotonic()-start, utc=utc()))
    note = read(SUMMARY)
    assert note["spec"] == spec
    for k,v in note["files"].items():
        assert sha(HOME/(k+".csv")) == v
    return note["utc"]


def test():
    phrase = "a new update today"
    old = [ip.surface("Statements: a new\nupdate today only")]
    assert previous_hit(phrase, [], set()) == (False,False)
    assert previous_hit(phrase, old, set()) == (True,False)
    assert previous_hit(phrase, old, {phrase}) == (True,True)
    assert previous_hit("Other new detail today", old, set()) == (False,False)
    assert previous_hit("", old, set()) == (False,False)
    return len(GROUPS), len(tuple(paired()))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("op", choices=("test","report","verify"))
    arg = parser.parse_args()
    with ip.locked_task("quote_history"):
        print(test() if arg.op=="test" else report(arg.op=="verify"))
