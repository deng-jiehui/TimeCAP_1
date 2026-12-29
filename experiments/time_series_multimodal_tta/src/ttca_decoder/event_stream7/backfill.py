"""Retry missing official snapshots only. Observe IEM's back-off, no parallel IEM calls."""
from download import *
import sys


def restore(kind):
    path0=DOWNLOADS/(kind+".json")
    path1=DOWNLOADS/(kind+"_backfill.json")
    if path1.exists():return
    records=read(path0)
    st=records["status"].copy()
    files=records["files"].copy()
    start=monotonic()
    with requests.Session() as s:
        s.headers.update({"User-Agent":"TimeCAP archived public data academic research/1.0"})
        for key,url,params,head in items(kind):
            if st[key]=="ok":
                payload(key)
                continue
            url=url.replace("https://cdn.cboe.com/","https://cdn-api.cboe.com/")
            if path(key).exists():
                payload(key)
                status="ok"
            else:
                for delay in (5,30,90):
                    sleep(delay if kind=="air" else 1.)
                    status=collect(s,key,url,params,head)
                    if status!="429" or kind!="air":break
            print(utc(),key,status,flush=True)
            if status=="429":break
            st[key]=status
            if status=="ok":
                files[key]=sha(path(key).with_suffix(".json"))
    publish(path1,dict(code=sha(Path(__file__)),initial=sha(path0),counts=dict(Counter(st.values())),
               status=st,files=files,seconds=monotonic()-start,utc=utc()))


if __name__=="__main__":
    for kind in sys.argv[1:]:
        assert kind in {"air","market"}
        restore(kind)
