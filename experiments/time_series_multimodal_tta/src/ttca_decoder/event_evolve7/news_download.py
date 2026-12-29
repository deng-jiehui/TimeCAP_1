"""Recover only official, datable news and physical observations from the original training dates."""
from news_setup import *
from stream_config import HISTORY,CACHE
from collect_bodies import safe
from bs4 import BeautifulSoup
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse
from time import sleep
from io import BytesIO
from pypdf import PdfReader
from editions import simplify,issue
from datetime import date
import requests,download,collect_bodies,publishers

SOURCE=EXTERNAL/"raw"
ACQUIRED=RUN/"news/download.json"
BOJ="https://www.boj.or.jp/en/about/press/danwa/dan2003a.pdf"
BRIEF="https://www.who.int/news-room/speeches/item/who-director-general-s-opening-remarks-at-the-media-briefing-on-covid-19---{}-march-2020"
PRESS=HISTORY/"index/docs.json"


def public_pages():
    assert read(PRESS.with_name("complete.json"))["files"][PRESS.name]==sha(PRESS)
    spans={}
    for t in TASKS:
        times=data(t,"later")["times"]
        tags=("WHO","CDC") if t.startswith("health") else ("BOJ","FED","ECB") if t.startswith("finance") else ()
        for key in tags:spans.setdefault(key,[]).append((int(min(times))-14*DAY,int(max(times))))
    pages={}
    for d in read(PRESS):
        if not any(a<=d["ts"]<=b for a,b in spans.get(d["issuer"],())):continue
        if not safe(d["url"]):continue
        if d["issuer"] in ("CDC","WHO") and not re.search(
              r"flu\b|pneumon|respiratory|vaccin|influenza|immuniza|outpatient|death|mortality|hospitaliz",d["text"],re.I):
            continue
        k=sha256(d["url"].encode()).hexdigest()
        pages.setdefault(k,dict(key=k,**d))
    return pages


def dated_files():
    for day in (2,3,11):
        yield "international_"+str(day),BRIEF.format(day),{},b"html"
    yield "governor",BOJ,{},b"%PDF"
    for j in range(7):
        dt=date(2018,9,22)+timedelta(days=7*j)
        year,week,_=(dt-timedelta(days=3)).isocalendar()
        year-=int(week<40)
        yield ("weekly_"+dt.isoformat(),
             f"https://www.cdc.gov/flu/weekly/weeklyarchives{year}-{year+1}/Week{week:02}.htm",{},b"Season Week")
    for name in ("PFM","SPS"):
        params=dict(pil=",".join(name+code[-3:] for code,_ in download.PILS.values()),fmt="zip",
               order="asc",limit=9999,sdate="2013-11-09T00:00Z",edate="2013-12-06T00:00Z")
        yield name,"https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py",params,b"PK"
    for site in sum(download.AIR.values(),[]):
        params=dict(station=site[1:],data=["metar","wxcodes","p01i","tmpf","dwpf","mslp","vsby","sknt",
          "drct","skyc1","skyl1"],year1=2013,month1=11,day1=9,year2=2013,month2=12,day2=6,
          tz="Etc/UTC",format="onlycomma",latlon="no",elev="no",missing="M",trace="T",direct="no",report_type=4)
        yield "speci_"+site,download.SERVICE+"asos.py",params,b"station,valid,"


def captured(v):
    assert v["version"]==sha(Path(__file__)) and v["base"]==sha(MARK) and v["source"]==sha(PRESS)
    for k,val in v["raw"].items():
        path=SOURCE/(k+".json")
        assert v["status"][k]=="ok" and sha(path)==val
        if k not in v["extra"]:
            assert sha(SOURCE/k)==read(path)["sha256"]
        else:assert sha(SOURCE/(k+".gz"))==read(path)["sha256"]
    return v


def collect():
    if ACQUIRED.exists():return captured(read(ACQUIRED))
    check()
    start=monotonic()
    ACQUIRED.parent.mkdir(exist_ok=True,parents=True)
    SOURCE.mkdir(parents=True,exist_ok=True)
    pages=public_pages()
    extra=list(dated_files())
    codes={};blocked=set()
    with patch.object(download,"RAW",SOURCE),patch.object(collect_bodies,"CACHE",SOURCE),requests.Session() as ses:
        ses.headers["User-Agent"]="TimeCAP historical release research/1.0"
        for key,url,params,head in extra+[(k,d["url"],None,None)for k,d in pages.items()]:
            host=urlparse(url).hostname
            if host in blocked:codes[key]="host_limited";continue
            if (SOURCE/(key+".json")).exists():state="cached"
            elif params is None and (CACHE/(key+".json")).exists():
                record=read(CACHE/(key+".json"))
                assert record["source"]==url and record["sha256"]==sha(CACHE/key)
                for file in (key,key+".json"):collect_bodies.save(SOURCE/file,(CACHE/file).read_bytes())
                state="cached"
            else:
                sleep(.85)
                state=download.collect(ses,key,url,params,head) if head is not None else collect_bodies.one(ses,pages[key])
            print(utc(),key[:20],state,flush=True)
            if state in ("limited","429"):blocked.add(host)
            codes[key]="ok" if state=="cached" else state
    payloads={k:sha(SOURCE/(k+".json")) for k,v in codes.items() if v=="ok"}
    publish(ACQUIRED,dict(version=sha(Path(__file__)),base=sha(MARK),status=codes,raw=payloads,source=sha(PRESS),
        extra=[x[0]for x in extra],pages=pages,seconds=monotonic()-start,utc=utc()))
    return captured(read(ACQUIRED))


if __name__=="__main__":
    print(Counter(collect()["status"].values()))
