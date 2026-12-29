"""Training-stream provenance for marginal evidence. No forecast outcomes, hidden answers or new judgments."""
from collections import defaultdict, Counter
from argparse import ArgumentParser
from pathlib import Path
import initiative_policy as ip
import quotation_history as qh
from delegate_train import A, read, publish, utc, sha, table, digest, monotonic

ROOT = qh.HOME / "training"
FILE = ROOT / "inventory.json"


def review():
    first = ip.feedback()
    rows = read(ip.CACHE_0)["records"]
    bank = ip.read_first(ip.JOBS)
    lookup = {(x["id"],x["route"]):x for x in rows}
    assert len(rows) == len(lookup) == 4 * len(first)
    seen, by_method = defaultdict(list), defaultdict(list)
    report = []
    with ip.expanded():
        for r in sorted(first, key=lambda x:(x["cut"],x["task"])):
            t, i, uid = r["task"], r["i"], r["id"]
            candidates = {}
            assert len(seen[t]) == 4*i
            for method in ip.EXPERIENCES:
                x = lookup[uid,method]
                assert x["end"] == r["end"] and x["published"] <= r["cut"] < r["end"]
                assert x["stage"] == A and x["slot"] >= 0 and len(by_method[t,method]) == i
                body = ip.passage(t,x["uid"],x["slot"])[0]
                assert digest(body) == x["checksum"]
                verified = r["support"][method]
                quote = ip.surface(bank[x["keys"]["quote"]].strip(' \n\t"\x60“”')) if verified else ""
                assert not verified or (quote in ip.surface(body) and len(quote.split()) >= 4)
                # Past proposals from all arms count only after they have actually been delivered.
                pooled = qh.previous_hit(quote,seen[t],set())[0]
                same = qh.previous_hit(quote,by_method[t,method],set())[0]
                assert pooled or not same
                candidates[method] = dict(body=ip.surface(body), raw=verified,
                    per_method=verified and not same, exploration=verified and not pooled)
            for j,g in enumerate(ip.COLD):
                a,b = candidates[g],candidates["auto"]
                values = {k:int(a[k])-int(b[k]) for k in ("raw","per_method","exploration")}
                assert r["credit"][j] == values["raw"]
                report.append(dict(id=uid, task=t, i=i, route=g, cut=r["cut"], end=r["end"],
                    raw_query=a["raw"], raw_auto=b["raw"], fresh_query=a["exploration"], fresh_auto=b["exploration"],
                    **values))
            # Never include other proposals at the same time in previous exposure.
            for name,x in candidates.items():
                by_method[t,name].append(x["body"])
                seen[t].append(x["body"])
    return report


def inventory(verify=False):
    spec = dict(source=sha(Path(__file__)), credit=sha(ip.COHORT), first=sha(ip.CACHE_0),
        criteria=sha(Path(qh.__file__)), outcomes=False,
        question="Before another fit, determine which earlier feedback actually depends on repeated text. "
          "Use only the first training period. The agent explored all four requests at an origin. A new "
          "excerpt must not have been available in earlier delivered passages for the same task. "
          "Simultaneous proposals do not count as prior exposure. The per-arm history is descriptive.")
    if verify:
        assert FILE.exists()
    if not FILE.exists():
        started = monotonic()
        ROOT.mkdir(exist_ok=True,parents=True)
        rows = review()
        results = []
        for kind in ("raw","per_method","exploration"):
            for t in (*ip.TASKS,"pooled"):
                part = [r for r in rows if r["task"] == t or t == "pooled"]
                counts = Counter(r[kind] for r in part)
                results.append(dict(task=t, scope=kind, positive=counts[1], negative=counts[-1],
                   tied=counts[0], affected=sum(r[kind]!=r["raw"] for r in part),
                   removed=sum(r["raw"]!=0 and r[kind]==0 for r in part),
                   added=sum(r["raw"]==0 and r[kind]!=0 for r in part),
                   reversed=sum(r["raw"]*r[kind]<0 for r in part)))
        hashes = dict(comparisons=table(ROOT/"comparisons.csv",rows),summary=table(ROOT/"summary.csv",results))
        publish(FILE,dict(spec=spec,files=hashes,utc=utc(),seconds=monotonic()-started))
    book = read(FILE)
    assert book["spec"] == spec
    for k,v in book["files"].items():
        assert sha(ROOT/(k+".csv")) == v
    return book["utc"]


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("op",choices=("audit","verify"))
    with ip.locked_task("previous_exposure"):
        print(inventory(cli.parse_args().op == "verify"))
