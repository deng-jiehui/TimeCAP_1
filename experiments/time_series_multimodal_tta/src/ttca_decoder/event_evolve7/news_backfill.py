"""Repair the supply of historically available evidence, using *training-only* questions.
The enrolled collection, weights, final questions, vector index and predictions remain unchanged.
"""
from news_reader import *
from archive_search import words
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from urllib.parse import urlparse
from time import sleep
import requests

FOLLOWUP=RUN/"training_backfill"
LOCAL=EXTERNAL/"training_backfill"
RECEIVED=FOLLOWUP/"download.json"
CHANNEL="second"
TTL_DAYS=14
# These are public issue descriptions, not query templates. Never transmit private questions or forecasts.
PAGES_TO_CHECK={
 "international":("2019-03-27","BEA","U.S. International Trade in Goods and Services, January 2019",
        "https://www.bea.gov/sites/default/files/2019-03/trad0119.pdf"),
 "employment":("2019-04-05","BLS","The Employment Situation March 2019. Unemployment rate and nonfarm payrolls",
        "https://www.bls.gov/news.release/archives/empsit_04052019.pdf"),
 "barriers":("2019-03-29","USTR","2019 National Trade Estimate Report on Foreign Trade Barriers",
        "https://ustr.gov/sites/default/files/2019_National_Trade_Estimate_Report.pdf"),
}


def historical_queries():
    rows=confirm(CHANNEL)["rows"]
    # Do not condition expansion on target outcomes, on the answers to the questions, or on the reader's judgment.
    return [r for r in rows if r["route"].startswith("impact_") and r["status"]=="search"]


def informative(text):
    return {w for w in words(text)if w.isalpha() and w not in ENGLISH_STOP_WORDS and len(w)>2}


def initial():
    rows=historical_queries()
    match={}
    for name,(day,issuer,title,link)in PAGES_TO_CHECK.items():
        ts=dated(day)+36*CLOCK
        covers=[]
        terms=informative(issuer+" "+title)
        for r in rows:
            hits=sorted(terms&informative(r["query"]))
            if hits and 0<=r["cut"]-ts<TTL_DAYS*DAY:
                covers.append(dict(id=r["id"],route=r["route"],common=hits))
        match[name]=covers
    return match


def capture():
    spec=dict(code=sha(Path(__file__)),feedback_used=False,requests=sha(rawfile(CHANNEL)),
        training_only=True,calendar=initial(),sources={n:list(v)for n,v in PAGES_TO_CHECK.items()})
    if not RECEIVED.exists():
        t0=monotonic()
        LOCAL.mkdir(exist_ok=True,parents=True)
        result={};sums={}
        limited=set()
        with requests.Session()as session,patch.object(download,"RAW",LOCAL):
            session.headers["User-Agent"]="TimeCAP-public-archive-research/1.0"
            for name,requests_ in spec["calendar"].items():
                if not requests_:
                    result[name]="no_timely_question"
                    continue
                link=PAGES_TO_CHECK[name][-1]
                host=urlparse(link).hostname
                if host in limited:
                    result[name]="host_limited"
                    continue
                if not (LOCAL/(name+".json")).exists():sleep(1.2)
                status=download.collect(session,name,link,{},b"%PDF")
                if status in ("429","limited","403"):limited.add(host)
                result[name]=status
                if status=="ok":
                    sums[name]=sha(LOCAL/(name+".json"))
                print(utc(),name,status,len(requests_),flush=True)
        publish(RECEIVED,dict(spec=spec,result=result,sums=sums,utc=utc(),seconds=monotonic()-t0))
    item=read(RECEIVED)
    assert item["spec"]==spec
    for k,h in item["sums"].items():assert sha(LOCAL/(k+".json"))==h
    return item


if __name__=="__main__":print(capture()["result"])
