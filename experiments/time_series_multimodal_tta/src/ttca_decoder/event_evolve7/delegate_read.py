"""Freeze one retrieval per writer, reuse identical passages and verify only the new evidence."""
import delegate_train as dt
import initiative_policy as ip
from delegate_train import (HOME, STORAGE, DESIGN, GENERATED, REAL, SHUFFLED, INITIAL, WRITERS,
    SEEDS, SEED, B, Model, Path, digest, sha, read, publish, utc, contextmanager,
    nullcontext, patch, ArgumentParser, monotonic, lru_cache, Counter, new_tag)
import shared_judge as judge

FOLDER = HOME / "read"
DATABASE = STORAGE / "index"
VECTORS = DATABASE / "vectors.sqlite"
BASE = DATABASE / "source.json"
VERSION = "custom_leads"
STAMP = DATABASE / (VERSION+"_dev.json")
FIXED = HOME / "actions.json"
INPUTS = FOLDER / "need.json"


@contextmanager
def isolated():
    assert ip.LOCAL_STAMP.exists() and GENERATED.exists()
    with patch.multiple(ip.earlier, DIR_DB=DATABASE, FILE_DB=VECTORS, SOURCE_DB=BASE, VECTOR_MARK=STAMP,
        SUFFIX=VERSION, MADE=GENERATED, calendar_questions=dt.written):
        with patch.multiple(ip.shared, DB_STABLE=ip.LOCAL_DB, V_MARK=ip.LOCAL_STAMP):
            yield


def embed(physical=None):
    dt.written()
    # The shared embedding code verifies ustc RTX 3090 physical 0/1, mapped to logical 2/3 before load.
    with isolated():
        return ip.earlier.vectors(physical)


def kind(status):
    assert status in ("invalid", "delegate", "search", "stop")
    return {"invalid":"auto", "delegate":"auto", "search":"author", "stop":"stop"}[status]


def resolve(row, auto, retrieve):
    method = kind(row["status"])
    assert row["id"] == auto["id"] and row["cut"] == auto["cut"] and row["task"] == auto["task"]
    if method == "auto":
        result = {k:v for k,v in auto.items() if k not in ("keys","objective_keys")}
        result["route"] = row["tag"]
    else:
        result = retrieve(row)
        assert bool(result["query"]) == (method == "author")
    if method == "stop":
        assert not result["uid"]
    return dict(result, requested=row["status"], selected=method, generated=row["key"])


def search(row):
    return ip.rowmeta(row["task"],B,row["i"],row["tag"],ip.text_of(row),row["topic"],row["status"])


def collect():
    # Only queries and metadata. No answer or forecast scores enter the search.
    control = ip.plan_shared()["records"]
    base = {r["id"]:r for r in control if r["route"] == "auto"}
    prior = {(r["id"],r["query"]):ip.identity(r) for r in control}
    rows = dt.written()
    assert len(base) == 107 and len(rows) == 749
    output = []
    with isolated(), ip.earlier.clone():
        for changed in (False,True):
            with (ip.expanded() if changed else nullcontext()):
                for r in rows:
                    t, i = r["task"], r["i"]
                    meta = ip.calendar(t, B, i)
                    if bool(meta["changed"]) != changed:
                        continue
                    entry = resolve(r, base[r["id"]], search)
                    assert entry["id"] == r["id"] and entry["cut"] == r["cut"]
                    if entry["uid"]:
                        assert ip.valid(ip.detail(entry["uid"]),ip.PLACES[t],entry["cut"],entry["end"])
                        assert entry["published"] <= entry["cut"] and (changed or entry["uid"] != meta["doc"])
                    assert prior.setdefault((entry["id"],entry["query"]),ip.identity(entry)) == ip.identity(entry)
                    output.append(entry)
    assert len(output) == len({(r["id"],r["route"]) for r in output}) == 749
    return output


@lru_cache(maxsize=2)
def freeze(build=False):
    spec = dict(source=sha(Path(__file__)), training=sha(DESIGN), proposals=sha(GENERATED), vectors=sha(STAMP),
        historical=sha(ip.ASSIGNMENT), catalogue=sha(ip.ISSUES), policy=sha(dt.SETUP), label_use=False,
        evaluation=sha(HOME/"evaluation.json"))
    if not FIXED.exists():
        assert build and not INPUTS.exists()
        started = monotonic()
        embed()
        records = collect()
        publish(FIXED, dict(spec=spec, records=records, utc=utc(), seconds=monotonic()-started,
                routed=dict(Counter(r["selected"] for r in records))))
    ledger = read(FIXED)
    assert ledger["spec"] == spec
    return ledger


def filename(j):
    assert j in ip.JOBS
    return FOLDER / (j+".json")


@lru_cache(maxsize=2)
def allocate(build=False):
    allocation = freeze()
    # Access only cached common-question responses, after the assignments are committed.
    old = ip.finished_shared()
    keys = set(k for row in ip.plan_shared()["records"] for k in row["objective_keys"].values())
    bank = {k:old[k] for k in keys}
    spec = dict(actions=sha(FIXED), cached=digest(bank), source=sha(ip.ASSIGNMENT),
                earlier=[sha(ip.shared_file(ip.AUDIT_SET, j)) for j in ip.JOBS])
    return ip.assign_rows(FOLDER, allocation["records"], bank, spec, build)


def answers(which, physical=None):
    material = allocate()
    # Same fixed 9B reader, RTX 3090 physical 0/1 -> CUDA 2/3 checked by shared launcher.
    with patch.object(judge, "shared_file", lambda folder,j:filename(j)):
        return judge.run_common(FOLDER, material, which, physical)


def test():
    source = dict(task="example", id="q", cut=1, query="reference", uid="article")
    req = dict(task="example", id="q", cut=1, tag="writer", key="entry")
    for k in ("delegate","invalid"):
        assert resolve(dict(req,status=k), source, None)["uid"] == "article"
    for k in ("search","stop"):
        q = resolve(dict(req,status=k),source,lambda _:{"query":"custom" if k=="search" else "",
                                                      "uid":"custom_doc" if k=="search" else ""})
        assert bool(q["uid"]) == (k=="search")
    assert source["query"] == "reference" and "selected" not in source
    return "verified single action, automatic fallback, explicit stop"


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("stage",choices=("test","embed","freeze","prepare",*ip.JOBS,"verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    arg = cli.parse_args()
    with ip.locked_task("delegate_read_"+arg.stage):
        if arg.stage == "test": print(test())
        elif arg.stage == "embed": print(embed(arg.physical))
        elif arg.stage == "freeze": print(freeze(True)["routed"])
        elif arg.stage == "prepare": print(allocate(True)[0]["counts"])
        elif arg.stage == "verify":
            assert all(filename(j).exists() for j in ip.JOBS)
            print(len(answers(ip.JOBS)))
        else: print(len(answers([arg.stage], arg.physical)))
