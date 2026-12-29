"""Fill missing years for existing public streams using pinned sources."""
from datetime import date, timedelta
from time import monotonic
import requests
from additions import AFOS, KINDS, OFFICES, REPO, REV, fetch
from study_config import RUN, publish, read, sha, utc


def acquire():
    t = monotonic()
    path=RUN/"extra"
    path.mkdir(exist_ok=True)
    final=path/"sources.json"
    if final.exists():
        assert all(sha(path/k)==v["sha256"] for k,v in read(final)["files"].items())
        return
    files={}
    with requests.Session() as client:
        start=date(2016,5,14)
        end=date(2017,12,1)
        while start<end:
            until=min(end,start+timedelta(days=100))
            fname=f"{start}_{until}.zip"
            params=dict(pil=",".join(x+y for x in KINDS for y in OFFICES),fmt="zip",order="asc",
                        limit=9999,sdate=str(start)+"T00:00Z",edate=str(until)+"T00:00Z")
            files[fname]=fetch(client,path/fname,AFOS,params)
            start=until
        for year in (2017,2018,2023):
            name=f"{year}_processed.json.xz"
            files[name]=fetch(client,path/name,REPO+"/resolve/"+REV+"/"+name)
    publish(final,dict(files=files,utc=utc(),seconds=monotonic()-t))


if __name__=="__main__":
    acquire()
