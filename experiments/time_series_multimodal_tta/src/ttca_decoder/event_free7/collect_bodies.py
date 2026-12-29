"""Fetch only institutional URLs from the signed public register. Never use an LLM-generated URL."""
import os
import json
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import monotonic,sleep
from urllib.parse import urlparse, urljoin
import re
import requests
from free_config import CACHE,ARCH,HISTORY,SOURCE,SPEC,DAY,pilot_times,read,sha,digest,utc,publish

HOSTS={"www.cdc.gov","www.federalreserve.gov","www.boj.or.jp","www.who.int",
       "www.ecb.europa.eu","www.ecb.int","www.boj.or.jp"}
PLAN=ARCH/"institutional.json"
RESULT=ARCH/"requests.json"


def safe(url):
    u=urlparse(url)
    return u.scheme=="https" and u.hostname in HOSTS and not u.username and u.port in (None,443)


def schedule():
    source=HISTORY/"index/docs.json"
    assert sha(source)==read(source.with_name("complete.json"))["files"][source.name]
    times=pilot_times()
    windows=sorted(set(t for rows in times.values() for t in rows))
    from bisect import bisect_right
    # Prioritize globally relevant titles for cache warming, independently of outcomes.
    sources=read(HISTORY/"discovery.json")["agent"]
    vocab=" ".join(q["question"]+" "+" ".join(sources[t]["needs"]) for t,q in SPEC.items())
    terms=set(re.findall("[a-z]{4,}",vocab.lower()))-set("will next over official update time correction".split())
    tasks={}
    for item in read(source):
        if item["issuer"] not in ("FED","CDC","BOJ","ECB","WHO"):
            continue
        url=item["url"]
        if not safe(url):
            continue
        pos=bisect_right(windows,item["ts"])
        if pos==len(windows) or windows[pos]-item["ts"]>14*DAY:
            continue
        hit=terms.intersection(re.findall("[a-z]{4,}",item["text"].lower()))
        tasks[url]=dict(issuer=item["issuer"],url=url,ts=item["ts"],uid=item["uid"],
                        key=sha256(url.encode()).hexdigest(),priority=int(bool(hit)))
    ordered=sorted(tasks.values(),key=lambda x:(-x["priority"],x["ts"],x["url"]))
    assert ordered
    publish(PLAN,dict(public_index=sha(source),clocks=digest(times),requests=ordered))
    return ordered


def save(path,raw):
    if path.exists():
        assert sha(path)==sha256(raw).hexdigest()
        return
    tmp=path.with_suffix(".tmp."+str(os.getpid()))
    with tmp.open("wb") as f:
        f.write(raw)
    os.link(tmp,path)
    tmp.unlink()


def one(s,record):
    path=CACHE/record["key"]
    url=record["url"]
    note=path.with_suffix(".json")
    if note.exists():
        data=read(note)
        assert data["source"]==url and data["sha256"]==sha(path)
        return "ok"
    try:
        for _ in range(4):
            if not safe(url):
                return "outside_registry"
            with s.get(url,allow_redirects=False,timeout=(6,18),stream=True) as reply:
                if reply.is_redirect:
                    url=urljoin(url,reply.headers["location"])
                    continue
                if reply.status_code==429:
                    return "limited"
                if reply.status_code!=200:
                    return str(reply.status_code)
                buf=bytearray()
                for block in reply.iter_content(65536):
                    buf.extend(block)
                    if len(buf)>12*1024**2:
                        return "large"
                if not (buf.startswith(b"%PDF-") or b"html" in buf[:2500].lower()):
                    return "format"
                save(path,buf)
                publish(note,dict(source=record["url"],resolved=url,sha256=sha(path),utc=utc(),
                    content_type=reply.headers.get("Content-Type",""),last_modified=reply.headers.get("Last-Modified","")))
                return "ok"
        return "redirect"
    except requests.RequestException as e:
        return type(e).__name__


def group(records):
    results={}
    with requests.Session() as s:
        s.headers.update({"User-Agent":"TimeCAP academic historical news archival study/1.0"})
        blocked=set()
        for i,r in enumerate(records):
            start=monotonic()
            host=urlparse(r["url"]).hostname
            state="limited" if host in blocked else one(s,r)
            if state=="limited":
                blocked.add(host)
            results[r["key"]]=state
            if (i+1)%40==0 or i==0:
                print(utc(),records[0]["issuer"],i+1,len(records),dict(Counter(results.values())),flush=True)
            if state!="limited" and (monotonic()-start)>.005:
                sleep(max(0.,.42-(monotonic()-start)))
    return results


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    if RESULT.exists():
        assert read(RESULT)["plan"]==sha(PLAN)
        print("already fetched")
        return
    start=monotonic()
    rows=schedule()
    by=defaultdict(list)
    for r in rows:
        by[urlparse(r["url"]).hostname].append(r)
    print(utc(),{h:len(v) for h,v in by.items()},flush=True)
    status={}
    # At most two network requests, one per host.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for results in pool.map(group,sorted(by.values(),key=len,reverse=True)):
            status.update(results)
    assert set(status)=={r["key"] for r in rows}
    publish(RESULT,dict(plan=sha(PLAN),status=status,counts=dict(Counter(status.values())),
                        seconds=monotonic()-start,utc=utc(),code=sha(Path(__file__))))
    print(utc(),"collected",Counter(status.values()),flush=True)


if __name__=="__main__":
    main()
