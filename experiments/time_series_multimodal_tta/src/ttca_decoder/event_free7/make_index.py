"""Build an immutable public document pool with per-origin time masks. CPU only."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from time import monotonic
import os
import json
import logging
import numpy as np
from free_config import (ARCH,INDEX,PREFLIGHT,TASKS,HISTORY,PAPER,HOURS,DAY,CACHE,HERE,sha,digest,read,
                         utc,publish,pilot_times)
from baseline import load
from raw_bodies import RAW,LOCAL
from publishers import unpack,Unavailable
from collect_bodies import PLAN,RESULT
from canonical import ALIAS
from print_editions import PRINT,parse_edition
from recovery import REPAIRS,repair,printed_header
from notice_period import Dated
from time_fields import facts
from scores import table

FILES=("make_index.py","publishers.py","canonical.py","collect_bodies.py","raw_bodies.py","free_config.py",
       "weekly.py","print_editions.py","recovery.py")
TEXT=CACHE/"indexed_v1"
corpus=lambda k:TEXT/("corpus_"+k+".jsonl")
PARTS=TEXT/("html_"+sha(HERE/"publishers.py")[:16])
RESERVED=("HWO","NOW","discussion")
PERIODIC=(*RESERVED,"weekly")


def parsed(rec,ref,doc,alias):
    f=PARTS/(ref["key"]+".json")
    if f.exists():
        item=read(f)
        assert item["key"]==rec["key"] and item["download"]==sha(CACHE/ref["key"])
        return item
    try:
        page=unpack(rec,ref,doc,alias)
        status="verified"
    except Unavailable as exc:
        status,page=str(exc),None
    except Exception as exc:
        # Leave the raw object intact and count unparseable documents. Never fall back to a title.
        if not (CACHE/ref["key"]).is_file() or isinstance(exc,AssertionError):
            raise
        status,page="parse_"+type(exc).__name__,None
    item=dict(key=rec["key"],download=sha(CACHE/ref["key"]),status=status,row=page)
    publish(f,item)
    return item


def supplemental(warm=False):
    docs={d["uid"]:d for d in read(HISTORY/"index/docs.json")}
    source=read(PLAN)
    assert sha(HISTORY/"index/docs.json")==source["public_index"]
    assert source["clocks"]==digest(pilot_times())
    aliases={}
    if ALIAS.exists():
        cfg=read(ALIAS)
        assert cfg["plan"]==sha(PLAN)
        aliases=cfg["results"]
    prints={}
    recovered={}
    if not warm:
        assert ALIAS.exists() and read(RESULT)["plan"]==read(PRINT)["plan"]==sha(PLAN)
        prints=read(PRINT)["results"]
        recovered=read(REPAIRS)["results"]
        states=read(RESULT)["status"]
    counts=Counter()
    rows=[]
    for rec in source["requests"]:
        key=rec["key"]
        alt=aliases.get(key,{})
        if (warm and (CACHE/(key+".json")).is_file()) or (not warm and states[key]=="ok"):
            ref=rec
        elif alt.get("status")=="ok":
            ref=alt
        elif recovered.get(key,{}).get("status")=="ok":
            ref=recovered[key]
        elif warm:
            continue
        else:
            rows.append(dict(uid=rec["uid"],issuer=rec["issuer"],canonical=False,words=0,
                             status="download_"+str(alt.get("status",states[key])),available=""))
            continue
        data=parsed(rec,ref,docs[rec["uid"]],ref is not rec)
        web_status=data["status"]
        edition=prints.get(key,{})
        if not warm and web_status in ("unexpected_document_format","no_publication_date"):
            extra=printed_header(rec,ref,docs[rec["uid"]])
            if extra:
                data=dict(status="verified",row=extra)
        if data["row"] is None and edition.get("status")=="ok":
            data=parse_edition(rec,edition,docs[rec["uid"]])
            ref=edition
        q=data["row"]
        rows.append(dict(uid=rec["uid"],issuer=rec["issuer"],canonical=ref is not rec,
                         words=len(q["body"].split()) if q else 0,status=data["status"],
                         available=q["ts"] if q else "",web_status=web_status,
                         print_download=edition.get("status",""),edition=q["evidence"] if q else ""))
        counts[data["status"]]+=1
        if len(rows)%200==0:
            print(utc(),"processed institutional",len(rows),dict(counts),flush=True)
        if q:
            yield q
    if not warm:
        assert len(rows)==len(source["requests"])
        for r in rows:
            r.setdefault("web_status",r["status"])
            r.setdefault("print_download","")
            r.setdefault("edition","")
        table(ARCH/"institutional_status.csv",rows)
    print(utc(),"institutional verification",dict(counts),flush=True)


def documents():
    assert sha(RAW)==read(LOCAL)["sha256"]
    days=sorted({c for dates in pilot_times().values() for c in dates})
    with RAW.open("rt",encoding="utf-8") as f:
        for line in f:
            q=json.loads(line)
            i=bisect_right(days,q["ts"])
            if i<len(days) and days[i]-q["ts"]<=HOURS*3600:
                yield q
    yield from supplemental()


def masked(pool):
    stamps=np.array([x["ts"] for x in pool])
    docket=Dated(PAPER)
    result={}
    coverage=[]
    for t in TASKS:
        z=load(t)
        subjects=frozenset(facts(t))
        n=Counter()
        for uid,cut,end in zip(z["ids"],z["times"],z["end"],strict=True):
            cut,end=int(cut),int(end)
            start,stop=np.searchsorted(stamps,[cut-HOURS*3600,cut],side="left")
            status=docket.at(cut,end,subjects)
            valid=status.local if subjects else status.live
            seen_ids,seen_sources,seen_content,seen_uid=set(),set(),set(),set()
            indices=[]
            for j in range(int(stop)-1,int(start)-1,-1):
                item=pool[j]
                assert 0<cut-item["ts"]<=HOURS*3600
                if item["stream"]=="active" and item["uid"] not in valid:
                    continue
                # Only the last known release of a periodic narrative is current at the cutoff.
                group=(item["issuer"],item["stream"])
                if item["stream"] in RESERVED:
                    if group in seen_sources:
                        continue
                    seen_sources.add(group)
                if item["url"] in seen_ids or item["content"] in seen_content or item["uid"] in seen_uid:
                    continue
                seen_uid.add(item["uid"])
                seen_ids.add(item["url"])
                seen_content.add(item["content"])
                indices.append(j)
            assert uid not in result
            result[str(uid)]=dict(cutoff=cut,end=end,eligible=indices)
            n["origins"]+=1
            n["nonempty"]+=bool(indices)
            n["support_two"]+=len(indices)>=2
            n["possible_reads"]+=len(indices)
        coverage.append(dict(task=t,**n))
    assert len(result)==757
    return result,coverage


def parents():
    return dict(pilot=sha(PREFLIGHT),local=sha(LOCAL),sources=sha(RESULT),canonical=sha(ALIAS),prints=sha(PRINT),
                retry=sha(REPAIRS),timing=sha(PAPER/"timing/metadata.json"),code={k:sha(HERE/k) for k in FILES})


def verify():
    note=read(INDEX)
    assert note["inputs"]==parents()
    for name,sig in note["files"].items():
        assert sha(ARCH/name)==sig
    assert sha(corpus(note["key"]))==note["corpus"]
    return note


def load_pool():
    meta=verify()
    with corpus(meta["key"]).open("rt",encoding="utf8") as f:
        docs=[json.loads(line) for line in f]
    assert len(docs)==meta["n"]
    return docs,read(ARCH/"windows.json")


def build():
    if INDEX.exists():
        return verify()
    start=monotonic()
    assert RESULT.exists() and ALIAS.exists() and LOCAL.exists() and PRINT.exists()
    repair()
    input_hashes=parents()
    key=digest(input_hashes)
    pool=sorted(documents(),key=lambda q:(q["ts"],q["content"],q["uid"]))
    assert all(sha256(q["body"].encode()).hexdigest()==q["content"] for q in pool)
    views,coverage=masked(pool)
    actual=sorted({i for v in views.values() for i in v["eligible"]})
    remap={j:i for i,j in enumerate(actual)}
    for v in views.values():
        v["eligible"]=[remap[i] for i in v["eligible"]]
    selected=[dict(pool[j],observed_only=pool[j]["stream"]=="LSR",
                   periodic=pool[j]["stream"] in PERIODIC) for j in actual]
    assert all(q["body"].strip() and q["body"]!=q["title"] for q in selected)
    path=corpus(key)
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("x",encoding="utf8") as f:
        for q in selected:
            f.write(json.dumps(q,ensure_ascii=False,separators=(",",":"))+"\n")
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        assert sha(path)==sha(tmp)
    else:
        os.link(tmp,path)
    tmp.unlink()
    metadata=[dict(index=i,uid=q["uid"],issuer=q["issuer"],stream=q["stream"],ts=q["ts"],
               content=q["content"],words=len(q["body"].split()),evidence=q["evidence"],
               observed_only=q["observed_only"],periodic=q["periodic"]) for i,q in enumerate(selected)]
    files={"windows.json":publish(ARCH/"windows.json",views),"coverage.csv":table(ARCH/"coverage.csv",coverage),
           "documents.csv":table(ARCH/"documents.csv",metadata),
           "institutional_status.csv":sha(ARCH/"institutional_status.csv")}
    data=dict(inputs=input_hashes,files=files,corpus=sha(path),key=key,n=len(selected),
              evidence=dict(Counter(q["evidence"] for q in selected)),age_hours=HOURS,
              streams=dict(Counter(q["stream"] for q in selected)),available=len(pool),coverage=coverage,
              long_documents=sum(q["words"]>148 for q in metadata),words=sum(q["words"] for q in metadata),
              utc=utc(),seconds=monotonic()-start)
    publish(INDEX,data)
    print(utc(),"sealed",len(selected),data["streams"],flush=True)
    return data


if __name__=="__main__":
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    p=ArgumentParser()
    p.add_argument("action",choices=("warm","build","check"))
    a=p.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    if a.action=="warm":
        print("valid",sum(1 for q in supplemental(True)))
    elif a.action=="build":
        build()
    else:
        verify()
