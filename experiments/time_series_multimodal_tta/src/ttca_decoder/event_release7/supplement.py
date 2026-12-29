"""Dated sources for the later former calibration period, cached separately."""
from windows_release import *
from datetime import date,timedelta
from collections import Counter
from argparse import ArgumentParser
from unittest.mock import patch
from time import sleep
import stream_base,download,requests

LATER_RAW=EXTRA_HOME/"raw"
NOTES=RUN/"downloads"
ORIGINAL=download.items
URI="https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"


def items(kind):
    if kind=="air":
        for k,u,params,h in ORIGINAL("air"):
            if not k.startswith("speci_"):continue
            yield k,u,dict(params,year1=2013,month1=5,day1=29,year2=2013,month2=8,day2=21),h
        for product in ("PFM","SPS","MWS","WCN","FFS","SVS"):
            start,end=date(2013,5,29),date(2013,8,21)
            while start<end:
                through=min(end,start+timedelta(days=28 if product=="PFM" else 98))
                params=dict(pil=",".join(product+key[-3:] for key,_ in download.PILS.values()),fmt="zip",
                        order="asc",limit=9999,sdate=start.isoformat()+"T00:00Z",edate=through.isoformat()+"T00:00Z")
                yield product+"_"+start.isoformat(),URI,params,b"PK"
                start=through
    if kind=="weekly":
        for start,last in ((date(2017,2,25),date(2017,4,8)),(date(2018,3,17),date(2018,6,23))):
            while start<=last:
                y,w,_=(start-timedelta(days=3)).isocalendar()
                season=y-int(w<40)
                url=f"https://www.cdc.gov/flu/weekly/weeklyarchives{season}-{season+1}/Week{w:02}.htm"
                yield "weekly_"+start.isoformat(),url,{},b"Season Week"
                start+=timedelta(days=7)


def use():
    return patch.multiple(download,RAW=LATER_RAW,DOWNLOADS=NOTES,items=items)


def sources():
    with patch.object(stream_base,"load",clock):
        return download.registry()


def download_air():
    # One request per six seconds, with a pause on rate-limit feedback, same date contract as before.
    note=NOTES/"air.json"
    if note.exists():return
    start=monotonic()
    status={}
    files={}
    LATER_RAW.mkdir(parents=True,exist_ok=True)
    with use(),requests.Session() as s:
        for k,u,p,h in items("air"):
            if not download.path(k).exists():sleep(6)
            result=download.collect(s,k,u,p,h)
            if result=="429":
                sleep(95)
                result=download.collect(s,k,u,p,h)
            if result=="ok":files[k]=sha(download.path(k).with_suffix(".json"))
            if result in ("403","429"):raise RuntimeError((k,result))
            status[k]=result
            print(utc(),k,result,flush=True)
    publish(note,dict(status=status,files=files,counts=dict(Counter(status.values())),
                 code=sha(Path(__file__)),utc=utc(),seconds=monotonic()-start))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("source",choices=("air","weekly","press"))
    name=p.parse_args().source
    if name=="air":download_air()
    else:
        with use(),patch.object(stream_base,"load",clock):
            download.fetch(name)
