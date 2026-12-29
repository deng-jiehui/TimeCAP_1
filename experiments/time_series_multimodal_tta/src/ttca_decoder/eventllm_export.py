"""Export label-free evidence summaries. Check literal retention, never infer factuality."""
from pathlib import Path
import argparse
import json
import re
from decimal import Decimal
from collections import defaultdict,Counter
from ground_reader import metadata,publish
import ground_data as gd


def retained(ds,evidence,text):
    if not evidence:
        return {}
    # Exact consecutive numeric values in order, ignoring punctuation and formatting.
    # Only a lexical check. It cannot verify unit, attribution, timing or meaning.
    numbers=[Decimal(x) for x in re.findall(r"\d+(?:\.\d+)?",text.replace("−","-"))]
    def has(nums):
        return any(numbers[i:i+len(nums)]==nums for i in range(len(numbers)))
    if ds.startswith("weather"):
        return dict(probabilities=has(evidence["p"]),amounts=has(evidence["q"]),
                    both=has(evidence["p"]+evidence["q"]))
    values=[Decimal(n) for n in re.findall(r"[+-]?\d+\.\d+",evidence["text"])]
    assert len(values)==4
    if ds.startswith("finance"):
        return dict(levels=all(x in numbers for x in values[:2]))
    return dict(rates=has(values))


def export(out,group):
    station=group=="stations"
    rows=gd.read(out/("stations.json" if station else "extended.json"))["rows"]
    repairs={r["id"]:r for r in gd.read(out/(group+"_check.json"))["rows"] if "complete" in r}
    dst=out/"summaries"/group
    dst.mkdir(parents=True,exist_ok=True)
    if not station:
        sources=gd.read(out/"sources.json")["events"]
    items=defaultdict(list)
    for r in rows:
        ds=r["ds"]
        key=r["keys"][-1] if station else r["key"]
        hist=r["summaries"]["history"] if station else r["summary"]
        original=r["summaries"]["rewrite"]
        fix=repairs.get(r["id"])
        complete=fix["complete"] if fix else original
        rec={k:r[k] for k in ["ds","id","date","split"]}
        if station:
            rec.update(external=r["taf"],issued=r["issue"],product=r["product"],history_input=r["obs"],
                       history_key=r["keys"][0])
        else:
            evidence=sources[r["id"]]["evidence"]
            rec.update(external=evidence["text"] if evidence else "",origin=sources[r["id"]]["origin"],
                       issued=evidence["asof"] if evidence else None,source_index=r["source"],
                       history_key=r.get("keys",[None])[0],retained=retained(ds,evidence,complete))
        if key:
            response=gd.read(out/"cache"/(key+".json"))
            assert response["text"]==original and (response["finish"]=="length")==bool(fix)
        if fix:
            fixed=gd.read(out/"cache"/(fix["receipt"]+".json"))
            assert fixed["text"]==complete and fixed["finish"]=="stop"
        rec.update(history=hist,direct=r["summaries"]["direct"],rewrite_160=original,
                   summary=complete,regenerated=bool(fix),key=key,complete_key=fix["receipt"] if fix else key)
        assert all(rec[k].strip() for k in ("history","direct","rewrite_160","summary"))
        items[ds].append(rec)
    audit={}
    for ds,rr in items.items():
        assert len(set(r["id"] for r in rr))==len(rr)
        path=dst/(ds+".jsonl")
        data="".join(json.dumps(s,ensure_ascii=False)+"\n" for s in rr).encode()
        if not path.exists():
            publish(path,lambda f:f.write(data))
        assert path.read_bytes()==data
        audit[ds]=dict(n=len(rr),external=sum(bool(r["external"]) for r in rr),
            repaired=sum(r["regenerated"] for r in rr),
            hold_repaired=sum(r["regenerated"] and r["split"]=="hold" for r in rr),
            literal_counts=dict(sum((Counter(r.get("retained",{})) for r in rr),Counter())),sha=gd.sha(path))
    return audit


def usage(out):
    counts=defaultdict(Counter)
    models=Counter()
    for f in (out/"cache").glob("*.json"):
        r=gd.read(f)
        assert r["key"]==f.stem
        models[r["model"]]+=1
        u=r["usage"]
        counts[str(r["max_tokens"])].update(requests=1,attempts=r["attempts"],
            input=u["prompt_tokens"],output=u["completion_tokens"],total=u["total_tokens"],
            cached=u.get("prompt_tokens_details",{}).get("cached_tokens",0))
    return dict(models=dict(models),by_limit=dict(counts))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--account",action="store_true")
    args=ap.parse_args()
    manifest={g:export(args.out,g) for g in ["seven","stations"]}
    print(json.dumps(manifest,indent=2))
    if args.account:
        metadata(args.out/"summaries/manifest.json",dict(panels=manifest,usage=usage(args.out)))

