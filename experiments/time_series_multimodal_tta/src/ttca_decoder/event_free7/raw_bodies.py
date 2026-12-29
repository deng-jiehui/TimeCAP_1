"""Re-ingest public archives. Keep complete textual payloads in a private cache outside Git."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
from time import monotonic
from datetime import datetime,timezone
from zipfile import ZipFile
from urllib.parse import urldefrag
import json
import lzma
import os
import re
from bs4 import BeautifulSoup
from free_config import ARCH,CACHE,SOURCE,HISTORY,PAPER,read,sha,utc,publish
from additions import bulletins
from common import digest
from index_public import files
from inputs import clean

LOCAL=ARCH/"local.json"
RAW=CACHE/"source_v1.jsonl"
FIELDS=("date_publish","date_download","date_modify","language","title","url","maintext","description")
MATCH=re.compile('^        "('+"|".join(FIELDS)+')": (.+)$')


def stamp(raw):
    # Same convention as the historical press ingest, without importing the evaluator.
    t=datetime.fromisoformat(raw.replace("Z","+00:00"))
    if not t.tzinfo:
        t=t.replace(tzinfo=timezone.utc)
    return int(t.timestamp())+(0 if any((t.hour,t.minute,t.second)) else 86400)


def raw_press(path):
    # Respect the original whitelist plus maintext. No market annotations or returns.
    active=None
    with lzma.open(path,"rt",encoding="utf8") as f:
        for line in f:
            if line=="    {\n":
                assert active is None
                active={}
            elif line.startswith("    }") and active is not None:
                yield active
                active=None
            elif active is not None and (m:=MATCH.match(line)):
                assert m[1] not in active
                active[m[1]]=json.loads(m[2].removesuffix(","))
        assert active is None


def press(path,check,stats):
    for q in raw_press(path):
        if q.get("language")!="en" or not all(q.get(k) for k in ("title","url","date_publish","date_download")):
            stats["missing_press_time_or_title"]+=1
            continue
        try:
            times=[stamp(q[k]) for k in ("date_publish","date_modify","date_download") if q.get(k)]
        except (ValueError,TypeError):
            stats["invalid_time"]+=1
            continue
        ts=max(times)+3600
        title=" ".join(q["title"].split())
        summary=" ".join((q.get("description") or "").split()[:100])
        text=q.get("maintext") or ""
        if not text.strip() or clean(text).casefold()==title.casefold():
            stats["empty_maintext"]+=1
            continue
        yield dict(uid=digest(["PRESS",ts,title,summary])[:24],issuer="PRESS",stream="news",
                   ts=ts,url=q["url"],title=title,body=text,sha256=check["sha256"],evidence="archived_maintext")


def records(path):
    assert sha(path)==read(path.with_suffix(".json"))["sha256"]
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def statements():
    editions=PAPER/"probes/text/editions"
    manifest=read(editions/"index.json")["files"]
    paths={}
    for path in editions.glob("press-*.html"):
        note=path.with_suffix(".html.json")
        assert sha(note)==manifest[note.name] and read(note)["sha256"]==sha(path)
        paths[sha(path)]=path
    for row in records(PAPER/"probes/text/articles.jsonl"):
        if row["stream"]!="statement":
            continue
        path=paths[row["sha256"]]
        soup=BeautifulSoup(path.read_bytes(),"lxml",from_encoding="utf-8")
        root=soup.select_one("#article") or soup.select_one("#content")
        assert root is not None
        for node in root.select("script,style,nav,aside,.socialShare,#lastUpdate"):
            node.decompose()
        row["body"]=" ".join(root.stripped_strings)
        row["evidence"]="archived_statement"
        yield row


def hazards():
    # The previous notices export clipped body text at 2000 characters. Match the raw ZIP member.
    folder=PAPER/"public/alerts"
    expected=read(PAPER/"notices.json")["index"]["alerts"]
    assert sha(folder/"index.json")==expected
    index={}
    for r in records(PAPER/"notices.jsonl"):
        if r["issuer"]=="NWS":
            _,member=urldefrag(r["url"])
            index.setdefault((r["sha256"],member),[]).append(r)
    for path,sig,url in files(folder,read(folder/"index.json")["files"]):
        with ZipFile(path) as f:
            for member in f.infolist():
                key=(sig,member.filename)
                if key not in index:
                    continue
                text=f.read(member).decode("ascii","replace").replace("\r","")
                for row in list(index[key]):
                    if not clean(text).startswith(clean(row["body"])):
                        continue
                    index[key].remove(row)
                    yield dict(row,body=text,stream="active",evidence="original_message")
    assert sum(map(len,index.values()))==0


def local(stats):
    for r in records(PAPER/"probes/text/dispatch.jsonl"):
        yield dict(r,evidence="original_discussion")
    yield from hazards()
    yield from statements()
    for root,manifest in ((SOURCE/"public/bulletins","index.json"),(SOURCE/"public/press","index.json"),
                          (HISTORY/"extra","sources.json")):
        for name,meta in read(root/manifest)["files"].items():
            f=root/name
            assert sha(f)==meta["sha256"]
            if name.endswith(".zip"):
                for r in bulletins(f,meta,stats):
                    yield dict(r,evidence="original_bulletin")
            elif name.endswith(".xz"):
                yield from press(f,meta,stats)
            else:
                raise ValueError(name)


def main():
    if LOCAL.exists():
        assert read(LOCAL)["sha256"]==sha(RAW) and read(LOCAL)["code"]==sha(Path(__file__))
        return
    start=monotonic()
    CACHE.mkdir(exist_ok=True,parents=True)
    tmp=RAW.with_suffix(".tmp."+str(os.getpid()))
    counts,stats,words=Counter(),Counter(),Counter()
    seen=set()
    with tmp.open("x",encoding="utf8") as f:
        for r in local(stats):
            body=clean(r["body"])
            assert body and len(r["uid"])==24
            signature=(r["uid"],r["ts"],r["url"])
            if signature in seen:
                stats["duplicate"]+=1
                continue
            seen.add(signature)
            r.update(body=body,content=sha256(body.encode()).hexdigest())
            counts[r["evidence"]]+=1
            words[r["evidence"]]+=len(body.split())
            f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
            if len(seen)%25000==0:
                print(utc(),len(seen),dict(counts),flush=True)
        f.flush()
        os.fsync(f.fileno())
    if RAW.exists():
        assert sha(RAW)==sha(tmp)
    else:
        os.link(tmp,RAW)
    tmp.unlink()
    publish(LOCAL,dict(sha256=sha(RAW),records=len(seen),counts=dict(counts),words=dict(words),
        excluded=dict(stats),code=sha(Path(__file__)),utc=utc(),seconds=monotonic()-start))
    print(utc(),"local bodies complete",len(seen),dict(counts),flush=True)


if __name__=="__main__":
    main()
