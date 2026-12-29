"""Build label-free event views from signed archived records and extra calendar years."""
from argparse import ArgumentParser
from collections import Counter
import json
from datetime import datetime,timezone
from pathlib import Path
from time import monotonic
import numpy as np
from study_config import RUN, SOURCE, PAPER, SPEC, HIST, read, sha, utc, publish, digest
from inputs import clean
from source_rows import press, bulletins, valid, META
from passages import record_sections, candidates
from time_fields import facts
from registry import library
from events import STREAMS

DAY=86400


def clocks():
    saved=read(SOURCE/"public/pages/slots.json")
    views=read(SOURCE/"public/pages/views.json")
    result={}
    for stage in ("fit","cal"):
        for task in SPEC:
            result[stage+"/"+task]=[int(views[k]["cut"]) for k in saved[stage+"/"+task]]
    # Only public calendar and issue times, no outcomes or test features.
    _,times,_=library(True)
    for task in SPEC:
        with np.load(HIST/"encoder"/(task+".npz"),allow_pickle=False) as z:
            result["paper/"+task]=times[task][z["test"]].astype(int).tolist()
    assert [sum(len(result[stage+"/"+t]) for t in SPEC) for stage in ("fit","cal","paper")]==[3194,1067,1782]
    return result


def records(views):
    sources={}
    # Reuse the signed early wire for all training dates.
    f=SOURCE/"public/wire.jsonl"
    assert sha(f)==read(f.with_suffix(".json"))["sha256"]
    with f.open() as stream:
        for line in stream:
            q=json.loads(line)
            if q["stream"] in STREAMS:
                sources[q["uid"]]=q
    f=PAPER/"probes/text/articles.jsonl"
    assert sha(f)==read(f.with_suffix(".json"))["sha256"]
    with f.open() as stream:
        for line in stream:
            q=json.loads(line)
            if q["stream"] in STREAMS:
                sources.setdefault(q["uid"],q)
    dates=[(t,"paper",i,cut) for t in SPEC for i,cut in enumerate(views["paper/"+t])]
    for q in valid(SOURCE,PAPER,dates):
        if q["stream"] in STREAMS:
            sources.setdefault(q["uid"],q)
    skip=Counter()
    root=RUN/"extra"
    for name,info in read(root/"sources.json")["files"].items():
        file=root/name
        assert sha(file)==info["sha256"]
        reader=press if name.endswith(".xz") else bulletins
        for q in reader(file,info,skip):
            if q["stream"] in STREAMS:
                sources.setdefault(q["uid"],q)
    print("public entries",len(sources),"unusable",skip,flush=True)
    return sorted(sources.values(),key=lambda q:(q["ts"],q["uid"]))


def build():
    dest=RUN/"index"
    dest.mkdir(exist_ok=True)
    seal=dest/"complete.json"
    if seal.exists():
        assert all(sha(dest/name)==fp for name,fp in read(seal)["files"].items())
        print("using index",sha(seal))
        return
    begin=monotonic()
    schedule=clocks()
    pool=records(schedule)
    times=np.array([q["ts"] for q in pool])
    rows=[]
    ix={}
    manifests={}
    counts={}
    for name,calendar in schedule.items():
        areas=sorted(facts(name.split("/")[1]))
        entries=[]
        for stamp in calendar:
            group=[]
            if stamp>0:
                for pos,rank in candidates(pool,times,stamp,areas):
                    if rank:
                        continue
                    q=pool[pos]
                    assert stamp-DAY*14<=q["ts"]<stamp and q["stream"] in STREAMS
                    if pos not in ix:
                        ix[pos]=len(rows)
                        fields={k:q[k] for k in ("issuer","stream","ts","uid","url","sha256")}
                        assert fields["issuer"] in META
                        # One citable excerpt per event. Duplicate headlines are counted only once.
                        body=next(record_sections(q))
                        title=q["title"]
                        text=body if title.casefold() in body.casefold() else title+" "+body
                        fields["text"]=clean(" ".join(text.split()[:148]))
                        fields["textsha"]=digest(fields["text"])
                        rows.append(fields)
                    group.append(ix[pos])
            entries.append(group)
        manifests[name]=dict(times=calendar,positions=entries)
        counts[name]=dict(n=len(entries),nonempty=sum(bool(a) for a in entries))
    files={}
    for name,doc in (("docs.json",rows),("views.json",manifests)):
        files[name]=publish(dest/name,doc)
    publish(seal,dict(files=files,counts=counts,n=len(rows),kinds=dict(Counter(x["stream"] for x in rows)),
                      source=sha(SOURCE/"public/wire.json"),extension=sha(RUN/"extra/sources.json"),
                      alerts=sha(PAPER/"notices.jsonl"),code=sha(Path(__file__)),utc=utc(),seconds=monotonic()-begin))
    print(read(seal)["kinds"],flush=True)


if __name__=="__main__":
    build()
