"""Archive official releases. Upstream URLs never come from generated strings or labels."""
from stream_config import *
from public_air import AIR,SERVICE
from origin7_zones import PILS
from collect_bodies import one,safe,save
from datetime import date,timedelta
from hashlib import sha256
from collections import Counter
from argparse import ArgumentParser
from time import sleep
from urllib.parse import urlparse
from io import BytesIO
from zipfile import ZipFile
import requests,re,gzip,logging

DOWNLOADS=OUT/"downloads"
RAW=ARCHIVE/"raw"
CODES=("VIX9D","VIX3M","GVZ","OVX","VXEWZ","VXFXI","TYVIX")
FED="https://www.federalreserve.gov/newsevents/pressreleases/monetary20180525a.htm"


def items(kind):
    if kind=="air":
        for station in sum(AIR.values(),[]):
            params=dict(station=station[1:],data=["metar","wxcodes","p01i","tmpf","dwpf","mslp","vsby","sknt",
                        "drct","skyc1","skyl1"],year1=2012,month1=9,day1=24,year2=2013,month2=6,day2=1,
                        tz="Etc/UTC",format="onlycomma",latlon="no",elev="no",missing="M",trace="T",
                        direct="no",report_type=4)
            yield "speci_"+station,SERVICE+"asos.py",params,b"station,valid,"
        for product in ("PFM","SPS","MWS","WCN","FFS","SVS"):
            start,end=date(2012,9,24),date(2013,6,1)
            while start<end:
                through=min(end,start+timedelta(days=28 if product=="PFM" else 98))
                params=dict(pil=",".join(product+code[-3:] for code,_ in PILS.values()),fmt="zip",
                        order="asc",limit=9999,sdate=start.isoformat()+"T00:00Z",edate=through.isoformat()+"T00:00Z")
                yield product+"_"+start.isoformat(),"https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py",params,b"PK"
                start=through
    if kind=="market":
        for code in CODES:
            yield code,"https://cdn.cboe.com/api/global/us_indices/daily_prices/"+code+"_History.csv",{},b"DATE,"
        yield "fed_meetings",FED,{},b"html"
    if kind=="weekly":
        for start,last in ((date(2016,1,16),date(2017,2,18)),(date(2017,4,15),date(2018,3,10))):
            while start<=last:
                year,week,_=(start-timedelta(days=3)).isocalendar()
                season=year-int(week<40)
                url=f"https://www.cdc.gov/flu/weekly/weeklyarchives{season}-{season+1}/Week{week:02}.htm"
                yield "weekly_"+start.isoformat(),url,{},b"Season Week"
                start+=timedelta(days=7)


def path(key):
    return RAW/(key+".gz")


def payload(key):
    p=path(key)
    note=read(p.with_suffix(".json"))
    assert sha(p)==note["sha256"]
    return gzip.decompress(p.read_bytes()),note


def collect(s,key,link,params,head):
    url=requests.Request("GET",link,params=params).prepare().url
    p=path(key)
    meta=p.with_suffix(".json")
    if meta.exists():
        assert read(meta)["url"]==url and sha(p)==read(meta)["sha256"]
        return "ok"
    for j in range(3):
        try:
            r=s.get(url,timeout=(12,110),allow_redirects=False)
            if r.status_code in (403,404,429):
                return str(r.status_code)
            r.raise_for_status()
            data=r.content
            if head==b"PK" and data.startswith(head):
                with ZipFile(BytesIO(data)) as z:
                    assert len(z.namelist())<9999
                    assert z.testzip() is None
            elif head in (b"html",b"Season Week"):
                if head.lower() not in data[:7000].lower():
                    return "unverified"
            elif not data.startswith(head):
                return "missing"
            save(p,gzip.compress(data,compresslevel=2,mtime=0))
            publish(meta,dict(key=key,url=url,sha256=sha(p),size=len(data),
                    modified=r.headers.get("Last-Modified",""),utc=utc()))
            return "ok"
        except (requests.RequestException,ValueError) as e:
            if j==2:return type(e).__name__
            sleep(2+j)
    raise RuntimeError()


def registry():
    from stream_base import load
    file=HISTORY/"index/docs.json"
    assert sha(file)==read(file.with_name("complete.json"))["files"][file.name]
    windows=[]
    for t in TASKS:
        z=load(t)
        times=z["times"][z["times"]>0]
        issuers=({"FED","ECB","BOJ"} if t.startswith("finance") else
                 {"WHO","CDC"} if t.startswith("health") else set())
        windows.append((min(times)-14*DAY,max(times),issuers))
    docs={}
    for d in read(file):
        if not any(a<=d["ts"]<=b and d["issuer"] in group for a,b,group in windows):
            continue
        if not safe(d["url"]):continue
        if d["issuer"] in ("WHO","CDC") and not re.search(
                r"flu\b|pneumon|respiratory|vaccin|influenza|immuniza|outpatient|death|mortality|hospitaliz",d["text"],re.I):
            continue
        key=sha256(d["url"].encode()).hexdigest()
        docs.setdefault(key,dict(key=key,**d))
    return docs


def fetch(kind):
    assert not os.getenv("CUDA_VISIBLE_DEVICES")
    RAW.mkdir(exist_ok=True,parents=True)
    start=monotonic()
    target=DOWNLOADS/(kind+".json")
    if target.exists():
        print(kind,read(target)["counts"])
        return
    status,receipts={},{}
    if kind=="press":
        docs=registry()
        source=[(key,d["url"],{},None) for key,d in docs.items()]
    else:
        source=list(items(kind))
    blocked=set()
    with requests.Session() as s:
        s.headers.update({"User-Agent":"TimeCAP archived public data academic research/1.0"})
        for j,(key,url,params,head) in enumerate(source):
            host=urlparse(url).hostname
            old=monotonic()
            result="limited" if host in blocked else (
                one(s,docs[key]) if kind=="press" else collect(s,key,url,params,head))
            if result in ("429","limited"):blocked.add(host)
            status[key]=result
            if result=="ok":
                p=CACHE/key if kind=="press" else path(key)
                receipts[key]=sha(p.with_suffix(".json"))
            if result!="ok" or j%10==0 or j+1==len(source):
                print(utc(),kind,j+1,len(source),key[:21],result,dict(Counter(status.values())),flush=True)
            if monotonic()-old>.005:sleep(max(0,.6-(monotonic()-old)))
    publish(target,dict(code=sha(Path(__file__)),files=receipts,status=status,counts=dict(Counter(status.values())),
        register=sha(HISTORY/"index/docs.json"),seconds=monotonic()-start,utc=utc()))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("kinds",nargs="+",choices=("air","market","weekly","press"))
    for name in p.parse_args().kinds:fetch(name)
