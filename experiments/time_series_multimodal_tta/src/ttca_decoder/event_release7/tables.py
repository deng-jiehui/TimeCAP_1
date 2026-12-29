"""Fetch only contemporaneous supporting tables linked by the verified weekly issues."""
from release_config import *
from download import payload
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from email.utils import parsedate_to_datetime
from time import sleep
import requests,gzip,re


def urls():
    for day,d in sorted(weekly_reports().items()):
        if not d["url"].endswith(".htm"):continue
        raw,note=payload("weekly_"+day)
        assert note["url"]==d["url"] and note["sha256"]==d["evidence"][0]
        page=BeautifulSoup(raw,"lxml")
        links={urljoin(d["url"],a["href"]) for a in page.select("a[href]")
               if re.search(r"/whoallregt_cl\d\d\.html$",a["href"],re.I)}
        if not links:continue
        assert len(links)==1
        url=links.pop()
        assert url.startswith("https://www.cdc.gov/flu/weekly/weeklyarchives")
        yield day,d,url


def get(session,day,d,url):
    f=CHARTS/(day+".gz")
    meta=f.with_suffix(".json")
    if meta.exists():
        note=read(meta)
        assert sha(f)==note["sha256"] and note["url"]==url
        return note
    sleep(.8)
    req=session.get(url,timeout=(8,20),allow_redirects=False)
    if req.status_code!=200:return dict(status=str(req.status_code),url=url)
    html=BeautifulSoup(req.content,"lxml")
    if not html.title or not html.select("table") or not req.headers.get("Last-Modified"):
        return dict(status="unverified",url=url)
    stamp=parsedate_to_datetime(req.headers["Last-Modified"])
    ts=max(d["ts"],int(stamp.timestamp())+3600)
    if not 4*DAY<ts-dated(day)<=28*DAY:return dict(status="late",url=url)
    save(f,gzip.compress(req.content,mtime=0))
    note=dict(status="ok",ts=ts,modified=stamp.isoformat(),url=url,day=day,parent=d["uid"],
              title=surface(html.title.get_text(" ")),sha256=sha(f),utc=utc())
    publish(meta,note)
    return note


def run():
    if RECEIPTS.exists():return
    start=monotonic()
    receipts={}
    CHARTS.mkdir(exist_ok=True,parents=True)
    with requests.Session() as session:
        for day,d,url in urls():
            try:item=get(session,day,d,url)
            except requests.RequestException as e:item=dict(status=type(e).__name__,url=url)
            receipts[day]=item
            print(utc(),day,item["status"],flush=True)
            if item["status"] in {"403","429"}:break
    publish(RECEIPTS,dict(articles=receipts,counts=dict(Counter(v["status"] for v in receipts.values())),
           stream=sha(LOCK),code=sha(Path(__file__)),utc=utc(),seconds=monotonic()-start))


if __name__=="__main__":run()
