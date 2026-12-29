"""Download press releases and economic reports from official, date-bounded indexes."""
from fact_base import *
import requests,download
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from time import sleep
from unittest.mock import patch

INDEX="https://ustr.gov/about-us/policy-offices/press-office/ustr-archives/2007-2017-press-releases/2019"
START="https://ustr.gov/about-us/policy-offices/press-office/press-releases/2019/"
FED="https://www.federalreserve.gov/monetarypolicy/beigebook2019"
HOME=COLD/"releases"
PAGES=FACTS/"inputs/press.json"


def document(key):
    with patch.object(download,"RAW",HOME):return download.payload(key)


def collect(s,key,url):
    assert url==INDEX or re.fullmatch(re.escape(START)+r"[a-z]+/[a-zA-Z0-9_/-]+",url) or re.fullmatch(re.escape(FED)+r"\d\d.htm",url)
    with patch.object(download,"RAW",HOME):
        return download.collect(s,key,url,{},b"html")


def register():
    raw,_=document("archive")
    html=BeautifulSoup(raw,"lxml")
    links={}
    for it in html.find_all("a",href=True):
        full=urljoin(INDEX,it["href"])
        if not full.startswith(START):continue
        use=re.fullmatch(r"(january|february|march|april|may|june|july)/[a-zA-Z0-9_/-]+",full[len(START):])
        if use:links["trade_"+digest(full)[:20]]=full
    assert len(links)>10
    for n in (1,3,4,6,7):links["survey_%02d"%n]=FED+("%02d.htm"%n)
    return dict(sorted(links.items()))


def acquire():
    HOME.mkdir(parents=True,exist_ok=True)
    if PAGES.exists():
        m=read(PAGES)
        assert m["code"]==sha(Path(__file__))
        return
    started=monotonic()
    with requests.Session() as session:
        assert collect(session,"archive",INDEX)=="ok"
        links=register()
        status,keys={},{}
        for key,url in links.items():
            cached=(HOME/(key+".json")).exists()
            status[key]=collect(session,key,url)
            if status[key]=="ok":keys[key]=sha(HOME/(key+".json"))
            print(utc(),key,status[key],flush=True)
            if status[key]=="429":raise RuntimeError("rate limited; stop")
            if not cached:sleep(.5)
    publish(PAGES,dict(utc=utc(),code=sha(Path(__file__)),index=sha(HOME/"archive.json"),links=links,
                        status=status,keys=keys,summary=dict(Counter(status.values())),seconds=monotonic()-started))


if __name__=="__main__":acquire()
