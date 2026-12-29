"""Original, time-stamped CONUS N0R arrays for all cities. No target answers or model calls."""
from stream_config import *
from records import PLACES,CLOCK
from stream_base import load
from collect_bodies import save
from email.utils import parsedate_to_datetime
from datetime import datetime,timezone
from collections import Counter
from time import sleep
from io import BytesIO
from PIL import Image
import requests

FOLDER=ARCHIVE/"n0r"
RECEIPT=OUT/"supplement/n0r.json"
ORIGIN="https://iem.weather.im/archive/data/"
MINUTES=(30,150)


def times():
    sequences=[load(t)["times"].tolist() for t in TASKS if PLACES[t]]
    assert len(sequences)==3 and all(s==sequences[0] for s in sequences)
    return [int(k) for k in sequences[0] if k>0]


def get_path(ts,suffix):
    return FOLDER/(str(ts)+"."+suffix)


def acquire(s,ts,suffix):
    file=get_path(ts,suffix)
    note=file.with_suffix("."+suffix+".json")
    name=datetime.fromtimestamp(ts,timezone.utc).strftime("%Y/%m/%d/GIS/uscomp/n0r_%Y%m%d%H%M")
    url=ORIGIN+name+"."+suffix
    if note.exists():
        rec=read(note)
        assert rec["sha256"]==sha(file) and rec["url"]==url
        return rec["status"],sha(note)
    for delay in (0,8,40):
        if delay:sleep(delay)
        before=monotonic()
        try:
            response=s.get(url,timeout=(9,38),allow_redirects=False)
            if response.status_code==404:return "missing",None
            if response.status_code in (403,429):return str(response.status_code),None
            response.raise_for_status()
            content=response.content
            status="ok"
            if suffix=="png":
                if not content.startswith(b"\x89PNG"):return "bad_format",None
                raster=Image.open(BytesIO(content))
                if raster.mode!="P" or raster.size!=(6000,2600):return "bad_shape",None
                raster.verify()
                when=response.headers.get("Last-Modified")
                modified=int(parsedate_to_datetime(when).timestamp()) if when else 0
                if not ts-1800<=modified<=ts+1200:status="unverified_time"
            else:
                modified=None
                assert tuple(map(float,content.split()))==(.01,0.,0.,-.01,-126.,50.)
            save(file,content)
            publish(note,dict(url=url,ts=int(ts),status=status,modified=modified,sha256=sha(file),utc=utc()))
            return status,sha(note)
        except (requests.RequestException,OSError) as e:
            if delay==40:return type(e).__name__,None
        finally:
            sleep(max(0.,2.6-(monotonic()-before)))


def run():
    if RECEIPT.exists():return
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    begin=monotonic()
    FOLDER.mkdir(parents=True,exist_ok=True)
    timeslots=times()
    files={}
    n=0
    with requests.Session() as client:
        for cut in (timeslots[0],timeslots[len(timeslots)//2],timeslots[-1]):
            key=cut-MINUTES[0]*60
            status,check=acquire(client,key,"wld")
            assert status=="ok"
            files[str(key)+".wld"]=dict(status=status,receipt=check)
        for cut in timeslots:
            for gap in MINUTES:
                ts=cut-60*gap
                status,check=acquire(client,ts,"png")
                if status in ("403","429"):raise RuntimeError("server limit, stopping: "+status)
                files[str(ts)+".png"]=dict(status=status,receipt=check)
                n+=1
                if n%20==0 or n<5 or status!="ok":
                    print(utc(),n,len(timeslots)*len(MINUTES),status,round(monotonic()-begin,2),flush=True)
    counts=Counter(v["status"] for k,v in files.items() if k.endswith("png"))
    publish(RECEIPT,dict(base=sha(SCREEN),code=sha(Path(__file__)),files=files,counts=dict(counts),
                minutes=MINUTES,n=n,seconds=monotonic()-begin,utc=utc()))
    print(utc(),dict(counts),flush=True)


if __name__=="__main__":run()
