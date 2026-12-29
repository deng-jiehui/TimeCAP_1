"""Retrieve only the exact printed editions linked by the publisher for migrated articles."""
from pathlib import Path
from urllib.parse import urljoin,urlparse
from collections import Counter
from time import sleep,monotonic
from hashlib import sha256
from lxml import html
import requests
import re
from free_config import ARCH,CACHE,read,sha,publish,utc
from collect_bodies import PLAN,one,safe

PRINT=ARCH/"weekly.json"


def candidate(row):
    location=row["url"]
    if not re.search(r"/mmwr/volumes/\d+/wr/[\w-]+\.htm$",location,re.I):
        return
    path=CACHE/row["key"]
    if not path.with_suffix(".json").is_file():
        return
    assert sha(path)==read(path.with_suffix(".json"))["sha256"]
    page=html.fromstring(path.read_bytes())
    stem=Path(urlparse(location).path).stem.lower()
    for ref in page.xpath("//a[@href]/@href"):
        url=urljoin(location,ref)
        p=urlparse(url)
        if safe(url) and p.hostname=="www.cdc.gov" and "/wr/pdfs/" in p.path and (
            Path(p.path).stem.lower() in (stem,stem+"-h") and p.path.lower().endswith(".pdf")):
            return url


def fetch():
    if PRINT.exists():
        assert read(PRINT)["plan"]==sha(PLAN)
        return
    start=monotonic()
    results={}
    with requests.Session() as s:
        s.headers.update({"User-Agent":"TimeCAP academic historical news archival study/1.0"})
        for r in read(PLAN)["requests"]:
            if r["issuer"]!="CDC":
                continue
            url=candidate(r)
            if not url:
                continue
            t0=monotonic()
            item=dict(url=url,key=sha256(url.encode()).hexdigest())
            item["status"]=one(s,item)
            results[r["key"]]=item
            if len(results)%40==0 or len(results)==1:
                print(utc(),len(results),Counter(x["status"] for x in results.values()),flush=True)
            if item["status"]=="limited":
                break
            if monotonic()-t0>.005:
                sleep(max(0.,.42-(monotonic()-t0)))
    publish(PRINT,dict(plan=sha(PLAN),results=results,seconds=monotonic()-start,
                       code=sha(Path(__file__)),utc=utc()))
    print(utc(),"finished",len(results),Counter(x["status"] for x in results.values()),flush=True)


if __name__=="__main__":
    fetch()
