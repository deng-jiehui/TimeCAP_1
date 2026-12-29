"""Historical city sensor inputs only. No TimeCAP targets or learned parameters."""
from argparse import ArgumentParser
from pathlib import Path
from datetime import datetime,timezone
from time import monotonic,sleep
import csv
import gzip
import hashlib
import json
import requests

from ground_reader import metadata, publish, sha
from paper_tools_cache import ROOT, read

AIR={'weather_ny':['KJFK','KLGA','KEWR'],'weather_sf':['KSFO','KOAK','KSJC'],
     'weather_hs':['KIAH','KHOU','KSGR']}
SERVICE='https://mesonet.agron.iastate.edu/cgi-bin/request/'
YEARS=range(2012,2018)


def resources():
    for j in range(3):
        for stations in AIR.values():
            code=stations[j]
            for product in ['NAM','GFS']:
                for y in YEARS:
                    params=dict(station=code,model=product,year1=y,month1=1,day1=1,hour1=0,
                                year2=y+1,month2=1,day2=1,hour2=0)
                    yield f'{code}_{product}_{y}', 'mos.py',params,b'runtime,ftime,model,'
            params=dict(station=code[1:],data=['p01i','wxcodes','tmpf','dwpf','sknt','drct','mslp','vsby',
                         'alti','skyc1','skyl1'],year1=2012,month1=9,day1=28,year2=2017,month2=11,day2=28,
                         tz='Etc/UTC',format='onlycomma',latlon='no',elev='no',missing='M',trace='T',
                         direct='no',report_type=3)
            yield f'{code}_surface','asos.py',params,b'station,valid,'
            if j<2 or code=='KEWR':
                params=dict(station=code,sts='2012-10-01T00:00Z',ets='2017-11-28T00:00Z',tz='UTC',fmt='csv')
                yield f'{code}_text','taf.py',params,b'station,valid,fx_valid,raw,'


def cached(url):
    key=hashlib.sha256(url.encode()).hexdigest()
    info=ROOT/'mos'/(key+'.meta.json')
    src=ROOT/'mos'/(key+'.csv.gz')
    if src.exists() and info.exists():
        rec=read(info)
        assert rec['url']==url and rec['sha256']==sha(src)
        return src.read_bytes()


def obtain(base,item,client,offline):
    tag,endpoint,params,head=item
    path=base/(tag+'.csv.gz')
    info=base/(tag+'.json')
    url=requests.Request('GET',SERVICE+endpoint,params=params).prepare().url
    if not info.exists():
        tic=monotonic()
        data=cached(url)
        reused=data is not None
        if not reused:
            if offline:raise FileNotFoundError(tag)
            for t in range(4):
                try:
                    r=client.get(url,timeout=(12,175),allow_redirects=False)
                    r.raise_for_status()
                    assert r.content.startswith(head),r.content[:52]
                    data=gzip.compress(r.content,mtime=0)
                    break
                except (requests.RequestException,AssertionError) as err:
                    if t==3:raise
                    print(tag,'retry',t+1,type(err).__name__,flush=True)
                    sleep(2**(t+1))
            sleep(.75)
        raw=gzip.decompress(data)
        assert raw.startswith(head)
        if path.exists():assert path.read_bytes()==data
        else:publish(path,lambda f:f.write(data))
        metadata(info,dict(name=tag,url=url,sha256=sha(path),raw=hashlib.sha256(raw).hexdigest(),
                        lines=raw.count(b'\n')-1,bytes=len(raw),reused=reused,seconds=monotonic()-tic,
                        date=datetime.now(timezone.utc).isoformat()))
    rec=read(info)
    assert rec['url']==url and rec['sha256']==sha(path)
    print(tag,rec['lines'],'local' if rec['reused'] else 'public',round(rec['seconds'],2),flush=True)
    return tag,rec


def run(out,offline,only):
    folder=out/'inputs'/'air'
    folder.mkdir(parents=True,exist_ok=True)
    begin=monotonic()
    rows={}
    missing=[]
    with requests.Session() as client:
        client.trust_env=False
        client.verify='/etc/ssl/certs/ca-certificates.crt'
        for item in resources():
            if only and not any(q in item[0] for q in only):continue
            try:
                key,meta=obtain(folder,item,client,offline)
            except (requests.RequestException,AssertionError) as err:
                print(item[0],str(err)[:120],flush=True)
                missing.append(item[0])
                continue
            rows[key]=meta
    if missing:raise RuntimeError(missing)
    if not only:
        file=folder.parent/'air.json'
        if file.exists():assert read(file)['records']==rows
        else:metadata(file,dict(sites=AIR,seed=2026,seconds=monotonic()-begin,records=rows,code=sha(Path(__file__))))
        print('Air receipts',len(rows),'local',sum(v['reused'] for v in rows.values()),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--only',nargs='+')
    a=p.parse_args()
    run(a.out,a.offline,a.only)
