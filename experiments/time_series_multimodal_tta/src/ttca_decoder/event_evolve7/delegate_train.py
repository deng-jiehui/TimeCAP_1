"""Fit the decision to write a news request or delegate to the reference query on earlier evidence."""
import initiative_policy as ip
from initiative_policy import (A, B, COLD, SEEDS, SEED, HYPER, RANK, BATCH, LIMIT, HERE, Model, REVISION,
    SYSTEM, EMB, LEADS, WIRE_CACHE, LOCK_EX, LOCK_NB, SEAL, TASKS, news_writer, clocked, patch,
    sha, digest, read, publish, utc, Path, table, data, queries, updated, new_tag, hardware,
    defaultdict, Counter, monotonic, ArgumentParser, lru_cache, contextmanager, nullcontext, np)
import retrieval_train as train
from retrieval_infer import coded, load_adapter, intercept

HOME = ip.NEUTRAL / "delegation"
DESIGN = HOME / "protocol.json"
SETUP = HOME / "credited.json"
WEIGHTS = HOME / "trained.json"
GENERATED = HOME / "written.json"
MODELS = HOME / "models"
STORAGE = WIRE_CACHE / "delegation"
REAL, SHUFFLED, INITIAL = "paired", "shuffled", "initial"
WRITERS = (REAL, SHUFFLED, INITIAL)
DEFAULT = "DEFAULT"


def prompt(t, s, i):
    original = news_writer.prompt(t, s, i)
    lead, sep, _ = original.partition(" Use STOP if no other")
    assert sep and lead.endswith("probability.")
    return (lead + "\nThe standard query uses the forecast question and observed history. "
        "Write a custom request when you expect it to find useful evidence the standard query would miss. "
        "Return DEFAULT to use the standard query. Return STOP only to avoid any search. "
        "Return just one of the following: news topic | search terms, DEFAULT, or STOP.")


def output(t, i, tag, key, text):
    row = news_writer.newrow(t, B, i, tag, key, text)
    if text.strip().upper() == DEFAULT:
        assert row["status"] == "invalid"
        row["status"] = "delegate"
    return row


def sign_shuffle(eligible):
    # Keep the unit of randomization at one origin, including all its non-tie proposals.
    groups = defaultdict(list)
    signs = {}
    for r in eligible:
        active = [v for v in r["credit"] if v]
        if active:
            assert len(set(active)) == 1 and active[0] in (-1, 1)
            signs[r["id"]] = active[0]
            groups[r["task"], len(active)].append(r["id"])
    rng = np.random.default_rng(SEED)
    control = {}
    for _, ids in sorted(groups.items()):
        perm = rng.permutation(len(ids))
        for uid, j in zip(ids, perm, strict=True):
            control[uid] = signs[ids[j]]
        assert Counter(signs[k] for k in ids) == Counter(control[k] for k in ids)
    return signs, control


@lru_cache(maxsize=1)
def inputs():
    history = ip.feedback()
    sources = {(r["id"], g):r for g in COLD for r in news_writer.cold(A, g)}
    assert len(sources) == len(history) * 3 == 321
    jobs, cases, schedules = {}, {}, {}
    with updated():
        for t, i in queries(B):
            z = data(t, B)
            cutoff, uid = int(z["times"][i]), str(z["ids"][i])
            available = ip.visible(history, cutoff)
            # Tied proposals have zero advantage and generate no pair. Use no future experience.
            relevant = [r for r in available if any(r["credit"])]
            group = digest([r["id"] for r in relevant])[:16]
            schedules[uid] = dict(task=t, i=i, history=group, cut=cutoff, latest=relevant[-1]["end"],
                                 available=len(available), prompt=digest(prompt(t,B,i)))
            if group in cases:
                assert cases[group]["ids"] == [r["id"] for r in relevant]
                continue
            credit, control = sign_shuffle(relevant)
            pairs = []
            for r in relevant:
                q = prompt(r["task"], A, r["i"])
                for g, value in zip(COLD, r["credit"], strict=True):
                    if not value:
                        continue
                    before = sources[r["id"], g]
                    assert ip.text_of(before) == r["questions"][g] and r["end"] < cutoff
                    assert value == credit[r["id"]]
                    assert before["end"] == r["end"] and before["status"] == "search"
                    keys = []
                    for answer in (before["raw"], DEFAULT):
                        h = digest([q, answer])
                        assert jobs.setdefault(h, (q, answer)) == (q, answer)
                        keys.append(h)
                    assert keys[0] != keys[1]
                    pairs.append(dict(id=r["id"], task=r["task"], lead=g, end=r["end"], keys=keys,
                                      paired=value, shuffled=control[r["id"]]))
            cases[group] = dict(ids=[r["id"] for r in relevant], comparisons=pairs)
    assert len(schedules) == 107
    assert all(r["latest"] < r["cut"] for r in schedules.values())
    return schedules, cases, jobs


def registered(make=False):
    policy = dict(source=sha(Path(__file__)), feedback=sha(ip.COHORT), receipt=sha(ip.FORM),
        events=sha(ip.ISSUES), fixed=sha(ip.STUDY), inputs=sha(ip.MARK), seeds=list(SEEDS), seed=SEED,
        training=HYPER, model=REVISION, token_limit=LIMIT, top_p=1, temperature=0, system=digest(SYSTEM),
        leads={g:sha(LEADS/A/(g+".json")) for g in COLD}, screen=sha(ip.PRE),
        versions={n:sha(HERE/(n+".py")) for n in ("news_writer", "query_lora", "retrieval_train", "dated_fit",
                    "news_rank", "news_reader", "shared_judge", "initiative", "initiative_policy")},
        training_credit="Use each nonzero first-period custom minus automatic shared-article support signal. "
            "Positive means prefer the generated topic and words over DEFAULT. Negative means the reverse. "
            "Ties remain in the log. Fit from frozen 9B for each UTC prefix ending strictly before a second "
            "period request. No task outcomes. Same hyperparameters, optimizer and number of comparisons.",
        controls="Untrained 9B with identical prompt; matched placebo permuting whole-origin signs within "
            "task and number of unequal proposals in that prefix; always automatic. No hand-coded topics. "
            "A valid custom request or DEFAULT costs one search, invalid format uses automatic, STOP costs zero. "
            "Use the same issue inventory, top passage, 9B, extraction and shared question across methods.",
        evaluation="All 107 previous training positions and three matched training seeds. Primary end point: "
            "equal-task common evidence support, paired vs always automatic, shuffled and untrained controls. "
            "Also compare controls vs automatic and original common writer with syntax fallback. "
            "Report paired calendar bootstrap 20000 draws, 8/4/16 blocks, exact majority McNemar, signed "
            "gains/losses, distinct articles and actual actions. No predictive scoring, labels or tuning. "
            "Both giving up custom search and using it everywhere are possible outcomes.")
    if not DESIGN.exists():
        assert make and ip.COHORT.exists() and not SETUP.exists() and not WEIGHTS.exists()
        publish(DESIGN, dict(spec=policy, utc=utc()))
    assert read(DESIGN)["spec"] == policy
    return policy


@lru_cache(maxsize=2)
def layout(make=False):
    registered(make)
    slots, sets, jobs = inputs()
    summary, cfg = [], {}
    for h, group in sets.items():
        rows = group["comparisons"]
        times = [r["cut"] for r in slots.values() if r["history"] == h]
        assert min(times) > max(r["end"] for r in rows)
        for g in (REAL, SHUFFLED):
            oriented = [r["keys"] if r[g] > 0 else r["keys"][::-1] for r in rows]
            cfg[g,h] = dict(pairs=oriented, count=len(rows), first=min(times))
        assert Counter(r[REAL] for r in rows) == Counter(r[SHUFFLED] for r in rows)
        summary.append(dict(prefix=h, origins=len(group["ids"]), assignments=len(times),
              positive=sum(r[REAL]>0 for r in rows), negative=sum(r[REAL]<0 for r in rows),
              placebo_changed=sum(r[REAL]!=r[SHUFFLED] for r in rows), first=min(times),
              latest=max(r["end"] for r in rows)))
    assert len({digest(v["pairs"]) for v in cfg.values()}) == len(cfg)
    spec = dict(protocol=sha(DESIGN), groups=sets, slots=slots, features=digest(jobs))
    if not SETUP.exists():
        assert make and not WEIGHTS.exists()
        publish(SETUP, dict(spec=spec, table=table(HOME/"schedule.csv", summary), utc=utc()))
    assert read(SETUP)["spec"] == spec and read(SETUP)["table"] == sha(HOME/"schedule.csv")
    return cfg, jobs, {}


def checkpoint(g, h, seed):
    assert g in (REAL, SHUFFLED) and seed in SEEDS
    return MODELS / f"{g}_{h}_r{RANK}_lr2e4_b{BATCH}_s{seed}.pt"


def fingerprint(stage):
    assert stage == A
    return dict(protocol=sha(DESIGN), comparisons=sha(SETUP), code=sha(Path(__file__)))


def cached(net, jobs, extra):
    assert not extra
    with patch.multiple(train, FEATURE_DIR=STORAGE/"activations", feature_key=fingerprint,
                        weights_ready=lambda _: WEIGHTS):
        return train.capture_saved(net, A, jobs)


@contextmanager
def training():
    records = layout()
    checker = clocked.verify_dated.__wrapped__
    with patch.multiple(clocked, WEIGHTSET=WEIGHTS, CALRUN=HOME, MODELS_=MODELS, sequence_key=fingerprint,
           date_ckpt=checkpoint, credit_sets=lambda:records, cache_=cached, verify_dated=checker):
        yield


@lru_cache(maxsize=1)
def loaded():
    assert WEIGHTS.exists()
    with training():
        return clocked.verify_dated()


def learn(physical):
    layout()
    # ustc RTX 3090 physical 0/1 only via logical CUDA 2/3, checked before any model load in fit_dated.
    if not WEIGHTS.exists():
        with training():
            clocked.fit_dated(physical)
    return loaded()


def batches():
    slots = inputs()[0]
    blocks = defaultdict(list)
    for t, i in queries(B):
        key = str(data(t,B)["ids"][i])
        blocks[slots[key]["history"]].append((t,i))
    return blocks


def write_group(g, physical=None, verify=False):
    assert g in WRITERS
    layout()
    if g != INITIAL:
        loaded()
    start = monotonic()
    book = HOME / (g+"_leads.json")
    if verify:
        assert book.exists()
    rows, parts = [], {}
    net = None
    try:
        for h, positions in batches().items():
            for seed in ((None,) if g == INITIAL else SEEDS):
                tag = g if seed is None else new_tag(g,seed)
                path = HOME / (tag+"_"+h+".json")
                weight = checkpoint(g,h,seed) if seed else None
                signature = sha(weight) if weight else "unaltered"
                with updated():
                    jobs = [(prompt(t,B,i),0) for t,i in positions]
                spec = dict(policy=sha(SETUP), adapter=signature, prefix=h, tag=tag, inputs=digest(jobs))
                if not path.exists():
                    assert not book.exists() and not verify
                    if net is None:
                        hardware(physical)  # ustc RTX 3090 physical 0/1 -> logical 2/3 only.
                        net = Model(HOME/(g+".sqlite"), physical)
                        net.model.requires_grad_(False)
                    adapter = load_adapter(net.model,weight).eval() if weight else None
                    with intercept(net.model,adapter) if adapter is not None else nullcontext():
                        with patch.object(net,"key",lambda text,n:coded(signature,text,n)):
                            values = net.run(g+" "+h, list(jobs))
                    del adapter
                    found = [output(t,i,tag,k,a) for (t,i),(k,a) in zip(positions,values,strict=True)]
                    publish(path, dict(spec=spec, rows=found, utc=utc()))
                note = read(path)
                assert note["spec"] == spec
                for r,(t,i),(msg,n) in zip(note["rows"],positions,jobs,strict=True):
                    assert r == output(t,i,tag,coded(signature,msg,n),r["raw"])
                    assert digest(msg) == inputs()[0][r["id"]]["prompt"]
                parts[path.name] = sha(path)
                rows.extend(note["rows"])
    finally:
        if net:
            net.close()
    assert len(rows) == len({(r["id"],r["tag"]) for r in rows}) == 107*(1 if g==INITIAL else len(SEEDS))
    summary = dict(setup=sha(SETUP), files=parts, rows=digest(rows), statuses=dict(Counter(r["status"] for r in rows)))
    if not book.exists():
        publish(book, dict(spec=summary, utc=utc(), seconds=monotonic()-start, device=net.device if net else None))
    assert read(book)["spec"] == summary
    return rows


@lru_cache(maxsize=2)
def written(make=False):
    collection = [r for g in WRITERS for r in write_group(g,verify=True)]
    sign = dict(training=sha(WEIGHTS), groups={g:sha(HOME/(g+"_leads.json")) for g in WRITERS},
                all=digest(collection))
    if not GENERATED.exists():
        assert make
        publish(GENERATED,dict(spec=sign,utc=utc()))
    assert read(GENERATED)["spec"] == sign and len(collection) == 749
    return collection


def test():
    sample = [dict(id=str(i),task="a",credit=[1,0,0] if i%2 else [-1,0,0]) for i in range(10)]
    x,y = sign_shuffle(sample)
    assert Counter(x.values()) == Counter(y.values()) and x != y
    t = TASKS[0]
    assert output(t,0,"x","key","DEFAULT")["status"] == "delegate"
    assert output(t,0,"x","key","STOP")["status"] == "stop"
    assert output(t,0,"x","key","broken!")["status"] == "invalid"
    assert output(t,0,"x","key","Local storm | coastal wind warning for the port tomorrow")["status"] == "search"
    sl, groups, jobs = inputs()
    return len(sl), len(groups), len(jobs)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("op", choices=("test","register","fit","check",*WRITERS,"verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    arg = cli.parse_args()
    with ip.locked_task("delegation_"+(arg.op if arg.op in WRITERS else "setup")):
        if arg.op == "test": print(test())
        elif arg.op == "register": print(len(layout(True)[0]), (HOME/"schedule.csv").read_text())
        elif arg.op == "fit": print(len(learn(arg.physical)["metadata"]))
        elif arg.op == "check": print(len(loaded()["metadata"]))
        elif arg.op == "verify": print(len(written(True)))
        else: print(Counter(r["status"] for r in write_group(arg.op, arg.physical)))
