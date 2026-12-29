"""Check printed editions, stable archive pointers, and publication lag on external news."""
from news_download import *
import logging
from editions import weekly
from inventory import MANUAL,bank,listing,doc,seal
from passages import sections,readable
from embed import EMB,clean
from news import RAW,LOCAL,relevance
from change_library import choices,finding
from earlier_news import compile_news,NOTICE,CURVE
from meters import measure,releases_at
from records import values
import airwire

EDITION=RUN/"news/dated.json"
PAGES=EXTERNAL/"vintages"
SITUATION="https://www.who.int/docs/default-source/coronaviruse/situation-reports/"
JOBS="https://www.bls.gov/news.release/archives/empsit_03062020.htm"


def schedule():
    for day in range(1,13):
        yield ("international_"+str(day),SITUATION+f"202003{day:02d}-sitrep-{day+40}-covid-19.pdf",b"%PDF")
    yield "labor",JOBS,b"html"


def retrieve():
    if EDITION.exists():return read(EDITION)
    captured(read(ACQUIRED))
    PAGES.mkdir(parents=True,exist_ok=True)
    begin=monotonic()
    receipts={}
    blocked=set()
    with requests.Session() as client,patch.object(download,"RAW",PAGES):
        for k,url,head in schedule():
            host=urlparse(url).netloc
            if host in blocked:continue
            sleep(1.)
            result=download.collect(client,k,url,{},head)
            if result=="429":blocked.add(host)
            receipts[k]=dict(url=url,status=result,record=sha(PAGES/(k+".json"))if result=="ok"else "")
            print(utc(),k,result,flush=True)
    publish(EDITION,dict(items=receipts,utc=utc(),duration=monotonic()-begin,code=sha(Path(__file__))))
    return read(EDITION)


if __name__=="__main__":retrieve()
