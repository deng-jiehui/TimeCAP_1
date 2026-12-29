"""Inspect dependence on individual histories. No training, new actions or re-scoring."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import csv

import numpy as np
import initiative_policy as ip

FOLDER = ip.MEM / "concentration"
INDEX = FOLDER / "design_check.json"
FINAL = FOLDER / "observed.json"


def next_experience(memory, context, query, original):
    """Keep ordering and credit fixed, remove every proposal from the closest origin."""
    base, proposals, keys, credits = memory
    sim = (base @ context + proposals @ query) * .5
    first = int(np.argmax(sim))
    assert keys[first][0] == original
    remaining = [i for i, key in enumerate(keys) if key[0] != original]
    assert remaining and len(remaining) == len(sim) - len(ip.COLD)
    alt = remaining[int(np.argmax(sim[remaining]))]
    return keys[alt], credits[alt], float(sim[first] - sim[alt])


def details():
    choices = ip.assignments_(verify=True)
    history = ip.feedback()
    articles = ip.plan_shared()["records"]
    assert ip.read(ip.DECISIONS)["utc"] <= ip.read(ip.ASSIGNMENT)["utc"]
    matches = {(x["id"], x["route"]): x for x in articles}
    assert len(matches) == len(articles)

    @lru_cache(maxsize=None)
    def encode(q):
        return ip.normalize_(ip.vec(ip.formatted(q)))

    memories = {}
    seen = set()
    output = []
    ordered = sorted(choices, key=lambda x: (x["policy"], x["arm"], x["seed"], x["task"], x["cut"]))
    with ip.common_index(), ip.earlier.clone():
        for x in ordered:
            uid, arm, seed = x["id"], x["arm"], x["seed"]
            a = matches[uid, ip.BASIC if arm == ip.BASIC else ip.new_tag(arm, seed)]
            query, state = a["query"], matches[uid, "auto"]["query"]
            assert ip.digest(query) == x["request"] and ip.digest(state) == x["automatic"]
            assert x["cut"] == a["cut"] and a["status"] == x["status"]
            group = x["policy"], arm, seed, x["task"]
            h = x["history"]
            if h not in memories:
                pool = ip.visible(history, x["cut"])
                assert ip.digest([r["id"] for r in pool]) == h
                memories[h] = ip.demo_memory(pool, encode)
            bank = memories[h]
            context = encode(state)
            request = encode(query) if query else None
            best, score, credit, picked = ip.recall(bank, context, request, a["status"])
            stream = ip.ACTION_MODES.index(x["policy"])
            assert x["credit"] == credit[stream] and picked[stream] == x["action"]
            assert abs(score - x["similarity"]) < 1e-10
            neighbor, gap, alternate = "", None, False
            if best is not None:
                assert best == (x["neighbor"], x["source_task"], x["proposal"], x["resolved"])
                key, values, gap = next_experience(bank, context, request, best[0])
                assert key[3] < x["cut"] and key[0] != best[0] and gap >= 0
                neighbor, alternate = key[0], bool(values[stream] > 0)
            use = x["action"] == "author"
            article = a if x["action"] != "auto" else matches[uid, "auto"]
            ident = article["uid"]
            # Repetition within the actual deployment stream, including earlier automatic requests.
            repeat = bool(ident and (*group, ident) in seen)
            if ident:
                assert article["published"] <= x["cut"]
                seen.add((*group, ident))
            output.append(dict(task=x["task"], id=uid, arm=arm, seed=seed, mode=x["policy"],
                  adopted=use, neighbor=x["neighbor"], alternative=neighbor, alternative_positive=alternate,
                  similarity_gap=gap, duplicate=repeat, request=x["request"], article=ident,
                  passage=article["checksum"], source=article["source"]))
    assert len(output) == 107 * len(ip.SEEDS) * len(ip.USERS) * len(ip.ACTION_MODES)
    return output


def groups(rows):
    for policy in ip.ACTION_MODES:
        for arm in (*ip.USERS, "pooled"):
            part = [r for r in rows if r["mode"] == policy and arm in (r["arm"], "pooled")]
            assert len(part) == 107 * len(ip.SEEDS) * (len(ip.USERS) if arm == "pooled" else 1)
            yield policy, arm, part


def summary(rows):
    out = []
    for mode, arm, part in groups(rows):
        used = [r for r in part if r["adopted"]]
        counts = Counter(r["neighbor"] for r in used)
        unique = {k:len({r[k] for r in used if r[k]}) for k in ("id", "request", "article", "passage", "source")}
        out.append(dict(mode=mode, arm=arm, rows=len(part), adopted=len(used), origins=unique["id"],
            history=len(counts), max_history=max(counts.values(), default=0), queries=unique["request"],
            documents=unique["article"], passages=unique["passage"], sources=unique["source"],
            duplicate=sum(r["duplicate"] for r in used), supported_again=sum(r["alternative_positive"] for r in used),
            newly_positive=sum(r["alternative_positive"] and not r["adopted"] for r in part)))
    return out


def inspect(verify=False):
    spec = dict(code=ip.sha(Path(__file__)), decisions=ip.sha(ip.DECISIONS), documents=ip.sha(ip.ASSIGNMENT),
        credit=ip.sha(ip.COHORT), vectors=ip.sha(ip.LOCAL_DB), policy=ip.sha(Path(ip.__file__)),
        method="For each existing assignment omit the nearest historical origin and all its proposals. "
        "Hold all other signs and their permutation fixed. No changed decisions deployed. Count all "
        "requests and distinct origins. Duplicate article inside the same task, writer, seed and policy. "
        "Describe actual verification differences by prior exposure and repeat support. No target lookup.")
    if verify:
        assert INDEX.exists()
    if not INDEX.exists():
        start = ip.monotonic()
        FOLDER.mkdir(exist_ok=True, parents=True)
        rows = details()
        info = summary(rows)
        files = dict(assignments=ip.table(FOLDER/"assignments.csv", rows),
                     totals=ip.table(FOLDER/"totals.csv", info))
        ip.publish(INDEX, dict(spec=spec, files=files, utc=ip.utc(), seconds=ip.monotonic()-start))
    report = ip.read(INDEX)
    assert report["spec"] == spec
    for k, h in report["files"].items():
        assert ip.sha(FOLDER/(k+".csv")) == h
    return report["utc"]


def observed(verify=False):
    inspect(True)
    manifest = ip.MEM / "results.json"
    source = ip.MEM / "outcomes.csv"
    assert ip.sha(source) == ip.read(manifest)["files"]["outcomes"]
    spec = dict(check=ip.sha(INDEX), results=ip.sha(manifest))
    if verify:
        assert FINAL.exists()
    if not FINAL.exists():
        start = ip.monotonic()
        with source.open() as stream:
            outcomes = {(x["mode"], x["arm"], x["id"], x["seed"]):x for x in csv.DictReader(stream)}
        with (FOLDER/"assignments.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        entries = []
        for mode, arm, part in groups(rows):
            for name, field in (("repeat_article", "duplicate"), ("next_positive", "alternative_positive")):
                for value in ("True", "False"):
                    cell = [r for r in part if r["adopted"] == "True" and r[field] == value]
                    actual = [outcomes[mode, r["arm"], r["id"], r["seed"]] for r in cell]
                    assert all(r["article"] == a["article"] and a["action"] == "author"
                               for r, a in zip(cell, actual, strict=True))
                    counts = {k:sum(r[k] == "True" for r in actual)
                              for k in ("agent_only", "automatic_only", "both_verified", "same_reading")}
                    entries.append(dict(mode=mode, arm=arm, grouping=name, present=value,
                        decisions=len(cell), origins=len({r["id"] for r in cell}), **counts))
        file = ip.table(FOLDER/"observed.csv", entries)
        ip.publish(FINAL, dict(spec=spec, file=file, utc=ip.utc(), seconds=ip.monotonic()-start))
    report = ip.read(FINAL)
    assert report["spec"] == spec and ip.sha(FOLDER/"observed.csv") == report["file"]
    return report["utc"]


def test():
    v = np.eye(3)
    history = [dict(id=str(i), task="t", end=i, questions=dict(zip(ip.EXPERIENCES, [0, i, i, i])),
                    credit=[1 if i == 0 else -1]*3) for i in range(3)]
    key, values, gap = next_experience(ip.demo_memory(history, lambda i:v[i]), v[0], v[0], "0")
    assert key[0] == "1" and values[0] == -1 and gap == .5
    return "All three proposals removed, tied alternate resolved in original order."


if __name__ == "__main__":
    parser = ip.ArgumentParser()
    parser.add_argument("stage", choices=("test", "inspect", "observed", "verify"))
    op = parser.parse_args().stage
    with ip.locked_task("memory_audit"):
        print(test() if op == "test" else inspect() if op == "inspect" else observed(op == "verify"))
