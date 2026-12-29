"""One bounded retry for transient public archive errors. Never retry authorization failures."""
from pathlib import Path
from time import monotonic,sleep
from collections import Counter
import requests
from free_config import ARCH,sha,read,publish,utc
from collect_bodies import PLAN,RESULT,one
from canonical import ALIAS
from datetime import datetime,timezone
from hashlib import sha256
from bs4 import BeautifulSoup
from publishers import dated,UPDATE,HEADINGS,pdf,Unavailable
from free_config import CACHE,DAY
from inputs import clean
import re

REPAIRS=ARCH/"recoveries.json"


def printed_header(row,ref,source):
    """Accept a damaged PDF dateline only if its exact date is still legible without kerning."""
    f=CACHE/ref["key"]
    meta=read(f.with_suffix(".json"))
    assert sha(f)==meta["sha256"] and meta["source"]==ref["url"]
    when=datetime.fromtimestamp(row["ts"]-36*3600,timezone.utc)
    with f.open("rb") as stream:
        is_pdf=stream.read(5)==b"%PDF-"
    if is_pdf:
        body,_,clocks=pdf(f)
    elif row["issuer"]=="BOJ":
        soup=BeautifulSoup(f.read_bytes(),"lxml",from_encoding="utf8")
        section=soup.select_one("main#contents")
        if not section:
            return None
        for tag in section.select("style,script,nav,aside,footer,iframe,form,button"):
            tag.decompose()
        body=clean(section.get_text(" ",strip=True))
        clocks=[]
        for tag in soup.select("meta[content]"):
            field=(tag.get("name") or tag.get("property") or "").lower()
            if any(term in field for term in ("modified","updated","publish","date")):
                clocks+=dated(tag["content"])
    else:
        return None
    head=re.sub(r"\s+","",body[:220]).lower()
    month=when.strftime("%B").lower()
    codes=[f"{month}0?{when.day},?{when.year}",f"0?{when.day}{month},?{when.year}"]
    if not any(re.search(r"(?<!\d)"+s+r"(?!\d)",head) for s in codes):
        return None
    for m in UPDATE.finditer(body):
        clocks+=dated(m[1])
    if clocks and max(clocks)>row["ts"]+2*DAY:
        return None
    title=source["text"].removeprefix(HEADINGS[row["issuer"]]).strip().split()
    for j in range(len(title)//2,0,-1):
        if title[:j]==title[-j:]:
            title=title[:j]
            break
    words=lambda s:set(re.findall("[a-z]{4,}",s.lower()))
    if len(words(body))<10 or not words(" ".join(title)).intersection(words(body)):
        return None
    return dict(uid=row["uid"],ts=max([row["ts"],*clocks]),issuer=row["issuer"],stream=source["stream"],
                title=HEADINGS[row["issuer"]]+" "+" ".join(title),body=body,
                content=sha256(body.encode()).hexdigest(),url=meta["resolved"],sha256=meta["sha256"],
                evidence="official_pdf" if is_pdf else "official_html",edition=row["ts"],
                updates=clocks,canonical=False)


def repair():
    start=monotonic()
    if REPAIRS.exists():
        assert read(REPAIRS)["primary"]==sha(RESULT) and read(REPAIRS)["canonical"]==sha(ALIAS)
        return
    states=read(RESULT)["status"]
    lookup=read(ALIAS)["results"]
    repaired={}
    with requests.Session() as s:
        s.headers.update({"User-Agent":"TimeCAP academic historical news archival study/1.0"})
        for r in read(PLAN)["requests"]:
            k=r["key"]
            a=lookup.get(k,dict(status=states[k],key=k,url=r["url"]))
            if a["status"] not in ("500","502","503","504","ConnectionError","ProxyError","ReadTimeout","ConnectTimeout"):
                continue
            res=one(s,a)
            repaired[k]=dict(key=a["key"],url=a["url"],status=res,prior=a["status"])
            if res=="limited":
                break
            sleep(.6)
    publish(REPAIRS,dict(primary=sha(RESULT),canonical=sha(ALIAS),results=repaired,
            utc=utc(),seconds=monotonic()-start,code=sha(Path(__file__))))
    print(utc(),"transient retries",Counter(v["status"] for v in repaired.values()),flush=True)
