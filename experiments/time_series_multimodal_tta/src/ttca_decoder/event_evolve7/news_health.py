"""Dated Pan American influenza updates. Retain only reports with verified original PDF editions."""
from news_editions import *
from contextlib import contextmanager

REPORTS=EXTERNAL/"surveillance"
CLINIC=RUN/"news/regional.json"
PAHO="https://www.paho.org/sites/default/files/2017-phe-flu-regional-update-ew-{}.pdf"


def fetch():
    if CLINIC.exists():return read(CLINIC)
    check()
    started=monotonic()
    REPORTS.mkdir(exist_ok=True,parents=True)
    receipts={}
    with requests.Session() as client,patch.object(download,"RAW",REPORTS):
        for week in range(42,49):
            url=PAHO.format(week)
            sleep(1.)
            k="region_"+str(week)
            rc=download.collect(client,k,url,{},b"%PDF")
            receipts[k]=dict(result=rc,proof=sha(REPORTS/(k+".json")) if rc=="ok" else None)
            print(utc(),week,rc,flush=True)
            if rc=="429":break
    publish(CLINIC,dict(data=receipts,seconds=monotonic()-started,utc=utc(),agent=sha(Path(__file__))))
    return read(CLINIC)


if __name__=="__main__":fetch()
