"""Repair legacy date-less links using only first-party canonical IDs and publication dates."""
from time import monotonic,sleep
from datetime import datetime,timezone
from collections import Counter
from pathlib import Path
from hashlib import sha256
from urllib.parse import urlparse
import requests
from collect_bodies import PLAN, one, safe
from free_config import CACHE, ARCH, DAY, utc, read, sha, publish

ALIAS=ARCH/"canonical.json"
BASE="https://www.who.int/api/news/newsitems"


def directory(s,year):
    for offset in range(0,6000,100):
        f=CACHE/f"who-{year}-{offset:04}.directory"
        if not f.exists():
            params={"$select":"Title,UrlName,ItemDefaultUrl,PublicationDateAndTime",
                    "$filter":f"PublicationDateAndTime ge {year}-01-01T00:00:00Z and PublicationDateAndTime lt {year+1}-01-01T00:00:00Z",
                    "$orderby":"PublicationDateAndTime asc,UrlName asc","$top":100,"$skip":offset}
            res=s.get(BASE,params=params,timeout=(10,35))
            res.raise_for_status()
            publish(f,dict(rows=res.json()["value"],url=res.url,utc=utc()))
            sleep(.5)
        rows=read(f)["rows"]
        yield f,rows
        if len(rows)<100:
            break


def run():
    if ALIAS.exists():
        assert read(ALIAS)["plan"]==sha(PLAN)
        return
    start=monotonic()
    tasks=[r for r in read(PLAN)["requests"] if r["issuer"]=="WHO" and "/news/item/" in r["url"]]
    years={datetime.fromtimestamp(q["ts"]-36*3600,timezone.utc).year for q in tasks}
    alt,paths={},{}
    with requests.Session() as s:
        s.headers.update({"User-Agent":"TimeCAP academic historical news archival study/1.0"})
        for year in sorted(years):
            for f,rows in directory(s,year):
                paths[f.name]=sha(f)
                for q in rows:
                    key=q.get("UrlName")
                    if not key or not q.get("ItemDefaultUrl"):
                        continue
                    url="https://www.who.int/news/item/"+q["ItemDefaultUrl"].lstrip("/")
                    ts=int(datetime.fromisoformat(q["PublicationDateAndTime"].replace("Z","+00:00")).timestamp())
                    if not safe(url):
                        continue
                    alt[key,ts//DAY]=url
            print(utc(),"catalog",year,len(alt),flush=True)
        results={}
        for r in tasks:
            key=urlparse(r["url"]).path.rsplit("/",1)[-1]
            url=alt.get((key,(r["ts"]-36*3600)//DAY))
            if not url or url==r["url"] or not safe(url):
                continue
            if (CACHE/r["key"]).exists():
                continue
            k=sha256(url.encode()).hexdigest()
            status=one(s,dict(url=url,key=k))
            results[r["key"]]=dict(key=k,url=url,status=status)
            if len(results)%40==0 or len(results)==1:
                print(utc(),len(results),"remapped",Counter(x["status"] for x in results.values()),flush=True)
            if status=="limited":
                break
            sleep(.4)
    publish(ALIAS,dict(plan=sha(PLAN),directory=paths,results=results,seconds=monotonic()-start,
                       utc=utc(),code=sha(Path(__file__))))
    print(utc(),"finished",len(results),Counter(x["status"] for x in results.values()),flush=True)


if __name__=="__main__":
    run()
