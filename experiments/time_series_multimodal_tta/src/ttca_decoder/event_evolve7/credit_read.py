"""Check refreshed training queries with one identical search budget and cached common readers."""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from collections import Counter

import credit_correction as cc
import delegate_read as earlier
import shared_judge as judge
import initiative_policy as ip
from credit_correction import B, HOME, STORAGE, sha, read, digest, publish, monotonic, utc

INDEX = STORAGE / "index"
DB = INDEX / "vectors.sqlite"
STAGE = "exposure"
STAMP = INDEX / (STAGE+"_dev.json")
FOLDER = HOME / "read"
LOCKED = HOME / "locked.json"
PREPARED = FOLDER / "need.json"


@contextmanager
def isolated():
    assert earlier.STAMP.exists() and cc.ISSUED.exists()
    with patch.multiple(ip.earlier, DIR_DB=INDEX, FILE_DB=DB, SOURCE_DB=INDEX/"source.json",
            VECTOR_MARK=STAMP, SUFFIX=STAGE, MADE=cc.ISSUED, calendar_questions=cc.written):
        with patch.multiple(ip.shared, DB_STABLE=earlier.VECTORS, V_MARK=earlier.STAMP):
            yield


def embed(physical=None):
    cc.written()
    # ustc RTX 3090 only via physical 0/1 -> logical 2/3, verified before the embedding load.
    with isolated():
        return ip.earlier.vectors(physical)


def reference():
    prior = ip.plan_shared()["records"]
    auto = {v["id"]:v for v in prior if v["route"]=="auto"}
    assert len(auto) == 107
    found = {}
    for record in prior + earlier.freeze()["records"]:
        token = record["id"],record["query"]
        assert ip.identity(found.setdefault(token,record)) == ip.identity(record)
    return auto, found


def requests():
    automatic, found = reference()
    queries = cc.written()
    output = []
    reused = Counter()
    def get(r):
        text = ip.text_of(r)
        key = r["id"], text
        if key in found:
            old = found[key]
            z = {k:v for k,v in old.items() if k not in ("keys","objective_keys","generated","selected","requested")}
            z.update(route=r["tag"], status=r["status"], topic=r["topic"])
            reused["matched"] += 1
            return z
        z = earlier.search(r)
        assert z["query"] == text
        reused["computed"] += 1
        found[key] = z
        return z
    with isolated(), ip.earlier.clone():
        for amended in (False,True):
            with (ip.expanded() if amended else nullcontext()):
                for r in queries:
                    t, i = r["task"], r["i"]
                    meta = ip.calendar(t,B,i)
                    if bool(meta["changed"]) != amended:
                        continue
                    row = earlier.resolve(r,automatic[r["id"]],get)
                    assert row["cut"] == r["cut"] and row["id"] == r["id"]
                    if row["selected"] == "auto":
                        reused["auto"] += 1
                    if row["uid"]:
                        assert row["published"] <= row["cut"] and (amended or row["uid"] != meta["doc"])
                        assert ip.valid(ip.detail(row["uid"]),ip.PLACES[t],row["cut"],row["end"])
                    output.append(row)
    assert len(output)==len({(v["id"],v["route"]) for v in output})==sum(reused.values())==642
    return output,dict(reused)


@lru_cache(maxsize=2)
def lock(create=False):
    spec = dict(proposals=sha(cc.ISSUED), plan=sha(cc.PLAN), reader=sha(Path(__file__)), vector=sha(STAMP),
         prior=sha(earlier.FIXED), inventory=sha(ip.ISSUES), evaluation=sha(HOME/"evaluation.json"))
    if not LOCKED.exists():
        assert create and not PREPARED.exists()
        started = monotonic()
        embed()
        rows, cached = requests()
        publish(LOCKED,dict(spec=spec,records=rows,reused=cached,utc=utc(),seconds=monotonic()-started))
    ledger = read(LOCKED)
    assert ledger["spec"] == spec
    return ledger


def answer_file(j):
    assert j in ip.JOBS
    return FOLDER/(j+".json")


@lru_cache(maxsize=2)
def allocate(create=False):
    ledger = lock()
    assert all(earlier.filename(j).exists() for j in ip.JOBS)
    cached = earlier.answers(ip.JOBS)
    spec = dict(locked=sha(LOCKED), previous=sha(earlier.INPUTS), replies=digest(cached))
    return ip.assign_rows(FOLDER,ledger["records"],cached,spec,create)


def answers(jobs, physical=None):
    material = allocate()
    # Model checks the ustc RTX 3090 mapping again before any uncached call.
    with patch.object(judge, "shared_file", lambda folder,j:answer_file(j)):
        return judge.run_common(FOLDER,material,jobs,physical)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("op",choices=("test","embed","lock","prepare","verify",*ip.JOBS))
    parser.add_argument("--physical",type=int,choices=(0,1))
    a = parser.parse_args()
    with ip.locked_task("new_read_"+a.op):
        if a.op=="test":
            print(earlier.test(), len(reference()[1]))
        elif a.op=="embed":print(embed(a.physical))
        elif a.op=="lock":print(lock(True)["reused"])
        elif a.op=="prepare":print(allocate(True)[0]["counts"])
        elif a.op=="verify":
            assert all(answer_file(j).exists() for j in ip.JOBS)
            print(len(answers(ip.JOBS)))
        else:print(len(answers([a.op],a.physical)))
