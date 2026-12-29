"""Obtain original weekly plots, without using a revised modern surveillance series."""
from early_base import *
from download import payload,path
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from email.utils import parsedate_to_datetime
from time import sleep
from io import BytesIO
from PIL import Image
import requests

FIG=STORE/"charts"
ISSUES=DEST/"official/charts.json"


def dates():
    for t,group in (("healthcare_positive","WHONPHL"),("healthcare_mortality","NCHS")):
        z=clock(t)
        start=z["times"][min(index(t,"learn"))]-28*DAY
        finish=max(z["times"])
        for file in sorted(path("example").parent.glob("weekly_*.json")):
            day=file.stem[7:]
            if start<=dated(day)<finish:yield t,group,day


def chart_urls(group,day):
    body,item=payload("weekly_"+day)
    soup=BeautifulSoup(body,"lxml")
    tags={urljoin(item["url"],tag["src"])for tag in soup.select("img[src]")
          if re.search("/"+group+r"\d{2}_small[.]gif$",tag["src"],re.I)}
    if len(tags)!=1 or not item["modified"]:return
    link=next(iter(tags))
    assert link.startswith("https://www.cdc.gov/flu/weekly/weeklyarchives")
    week=(datetime.fromisoformat(day)-timedelta(days=3)).isocalendar()[1]
    assert group+f"{week:02d}" in link
    return item,link,link.replace("_small.gif",".gif")


def acquire(s,group,day,key,url):
    target=FIG/(group+"_"+day+"_"+key+".gif")
    receipt=target.with_suffix(".json")
    if receipt.is_file():
        item=read(receipt)
        assert url==item["url"] and sha(target)==item["hash"]
        return item
    sleep(.95)
    try:r=s.get(url,timeout=(9,25),allow_redirects=False)
    except requests.RequestException as err:return dict(status=type(err).__name__)
    if r.status_code==429:raise RuntimeError("rate limited")
    if r.status_code!=200:return dict(status=str(r.status_code))
    if not r.content.startswith(b"GIF8") or not r.headers.get("Last-Modified"):
        return dict(status="unverified")
    modified=parsedate_to_datetime(r.headers["Last-Modified"])
    if not dated(day)+DAY<=modified.timestamp()<=dated(day)+28*DAY:return dict(status="outside")
    with Image.open(BytesIO(r.content)) as im:
        w,h=im.size
        assert im.n_frames==1 and w*h<8_000_000
        im.verify()
    save(target,r.content)
    note=dict(file=target.name,status="ok",url=url,width=w,height=h,modified=modified.isoformat(),
              time=int(modified.timestamp()),hash=sha(target),utc=utc())
    publish(receipt,note)
    return note


def fetch():
    if ISSUES.is_file():return
    screen()
    start=monotonic()
    FIG.mkdir(parents=True,exist_ok=True)
    rows=[]
    with requests.Session() as s:
        for t,group,day in dates():
            links=chart_urls(group,day)
            if not links:continue
            parent,small,full=links
            a=acquire(s,group,day,"small",small)
            if a["status"]=="403":break
            b=acquire(s,group,day,"full",full)
            if b["status"]=="403":break
            ts=int(parsedate_to_datetime(parent["modified"]).timestamp())
            rows.append(dict(t=t,group=group,day=day,week_url=parent["url"],week_hash=parent["sha256"],
                     week_time=ts,small=a,full=b))
            print(utc(),group,day,a["status"],b["status"],flush=True)
    publish(ISSUES,dict(code=sha(Path(__file__)),rows=rows,utc=utc(),seconds=monotonic()-start))


if __name__=="__main__":fetch()
