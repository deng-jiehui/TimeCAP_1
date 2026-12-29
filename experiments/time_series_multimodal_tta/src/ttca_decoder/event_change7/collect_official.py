"""Collect matched original company announcements and policy records. Internet requests use an audited allowlist."""
from early_base import *
import requests,download
from time import sleep
from bs4 import BeautifulSoup

URLS={
    "apple": "https://www.apple.com/newsroom/2019/04/apple-reports-second-quarter-results/",
    "amazon": "https://ir.aboutamazon.com/news-release/news-release-details/2019/Amazoncom-Announces-First-Quarter-Sales-up-17-to-597-Billion/default.aspx",
    "microsoft": "https://www.microsoft.com/en-us/Investor/earnings/FY-2019-Q3/press-release-webcast",
    "fed_release": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20190522a.htm",
    "fed_minutes": "https://www.federalreserve.gov/monetarypolicy/fomcminutes20190501.htm",
    "ussecond": "https://www.bea.gov/news/2019/gross-domestic-product-1st-quarter-2019-second-estimate-corporate-profits-1st-quarter",
    "usfirst": "https://www.bea.gov/news/blog/2019-04-26/gdp-increases-first-quarter",
    "jp": "https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_2019/g190425.htm",
    "fed_annual": "https://www.federalreserve.gov/monetarypolicy/fomchistorical2019.htm"
}
PRESS_RAW=STORE/"official"
REGISTRY=DEST/"official/snapshots.json"


def retrieve():
    if REGISTRY.exists():return
    screen()
    PRESS_RAW.mkdir(exist_ok=True,parents=True)
    start=monotonic()
    items={}
    with requests.Session() as session,patch.object(download,"RAW",PRESS_RAW):
        for name,url in URLS.items():
            state=download.collect(session,name,url,{},b"html")
            print(utc(),name,state,flush=True)
            if state=="429":raise RuntimeError("server limit")
            items[name]=dict(url=url,status=state,receipt=sha(PRESS_RAW/(name+".json")) if state=="ok" else "")
            sleep(.8)
    publish(REGISTRY,dict(items=items,code=sha(Path(__file__)),utc=utc(),seconds=monotonic()-start))


def page(key):
    reg=read(REGISTRY)
    assert reg["code"]==sha(Path(__file__))
    note=reg["items"][key]
    assert note["status"]=="ok" and note["receipt"]==sha(PRESS_RAW/(key+".json"))
    with patch.object(download,"RAW",PRESS_RAW):raw,s=download.payload(key)
    return BeautifulSoup(raw,"lxml"),s


if __name__=="__main__":retrieve()
