"""Point-in-time station observations and preceding-cycle GFS MOS with disjoint label access."""
import argparse
import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ablation_stats import RUNS, read, sha, write
from issued_analog_data import STATIONS, URL

OUT=RUNS/'timecap_evidence_agent_station_c01_k32_2024w40_seed2026'
TASKS=('weather_ny','weather_sf','weather_hs')
ASOS='https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py'
PHASE={'train':('2020-10-01','2023-09-28'),'cal':('2023-10-01','2024-09-28'),'test':('2024-10-01','2025-09-30')}
NUMERIC=['tmpf','relh','mslp','sknt','drct']


def snapshot(out,name,url,params,first):
    path=out/'sources'/(name+'.csv')
    manifest=path.with_suffix('.json')
    if manifest.exists():
        m=read(manifest)
        assert m['sha256']==sha(path) and m['params']==params and m['endpoint']==url
    else:
        for attempt in range(6):
            try:
                r=requests.get(url,params=params,timeout=(10,90))
                r.raise_for_status()
                if not r.content.startswith(first.encode()):
                    raise ValueError('Missing CSV header: '+r.text[:80])
                break
            except (requests.RequestException,ValueError):
                if attempt==5:raise
                time.sleep(min(30,2**(attempt+1)))
        temp=path.with_suffix('.partial')
        temp.write_bytes(r.content);os.replace(temp,path)
        write(manifest,dict(endpoint=url,params=params,url=r.url,sha256=sha(path)))
    return pd.read_csv(path,low_memory=False)


def subranges(a,b):
    for year in range(a.year,b.year+1):
        yield max(a,pd.Timestamp(year,1,1)),min(b,pd.Timestamp(year,12,31))


def obs(out,task,a,b,labels):
    frames=[]
    for start,end in subranges(a,b):
        stop=end+pd.Timedelta(days=1)
        params=dict(station=STATIONS[task][1:],data=['wxcodes'] if labels else NUMERIC,
                    year1=start.year,month1=start.month,day1=start.day,year2=stop.year,month2=stop.month,day2=stop.day,
                    tz='Etc/UTC',format='onlycomma',missing='M',trace='T',
                    report_type=[3,4] if labels else [3])
        f=snapshot(out,f"{task}_{'outcome' if labels else 'input'}_{start.date()}_{end.date()}",ASOS,params,'station,valid')
        assert set(f.station)=={STATIONS[task][1:]}
        f['stamp']=pd.to_datetime(f.valid);frames.append(f[f.stamp.between(start,stop,inclusive='left')])
    return pd.concat(frames).sort_values('stamp')


def forecasts(out,task,dates):
    frames=[]
    for a,b in subranges(dates.min()-pd.Timedelta(days=1),dates.max()-pd.Timedelta(days=1)):
        params=dict(station=STATIONS[task],model='GFS',year1=a.year,month1=a.month,day1=a.day,hour1=12,
                    year2=b.year,month2=b.month,day2=b.day,hour2=13)
        f=snapshot(out,f'{task}_mos_{a.date()}_{b.date()}',URL,params,'runtime,ftime')
        assert set(f.station)=={STATIONS[task]} and set(f.model)=={'GFS'}
        issue=pd.to_datetime(f.runtime);day=issue.dt.normalize()+pd.Timedelta(days=1)
        hour=(pd.to_datetime(f.ftime)-day).dt.total_seconds()/3600
        keep=(issue.dt.hour==12)&hour.isin([6,12,18,24])
        f=f.loc[keep].assign(day=day[keep],hour=hour[keep])
        frames.append(f)
    fields=['p06','q06','tmp','dpt','wsp','t06_1','pos','poz']
    f=pd.concat(frames)
    for col in fields:
        f[col]=pd.to_numeric(f[col],errors='coerce')
    f=f[['day','hour',*fields]].drop_duplicates().set_index(['day','hour'])
    if not f.index.is_unique:raise ValueError('Conflicting GFS cycles')
    v=f.reindex(pd.MultiIndex.from_product([dates,[6,12,18,24]]))[fields].to_numpy().reshape(-1,4,len(fields))
    p=v[:,:,:2].copy()
    p[(p<0)|(p>[100,6])]=np.nan
    p/=[100.,6.]
    guide=np.column_stack([p.reshape(-1,8),p.max(1),p.mean(1)])
    return guide,v[:,:,2:]


def targets(out,task,part):
    dates=pd.date_range(*PHASE[part])
    f=obs(out,task,dates.min(),dates.max(),True)
    def rain(codes):
        return any('RA' in w and not w.startswith(('-','VC')) for w in str(codes).split())
    f['wet']=f.wxcodes.map(rain)
    f['hour']=f.stamp.dt.floor('h')
    table=f.groupby(f.stamp.dt.normalize()).agg(wet=('wet','max'),hours=('hour','nunique')).reindex(dates)
    return np.where(table.hours>=22,table.wet.astype(float),np.nan)


def prepare(out,part):
    dest=out/part;dest.mkdir(exist_ok=True)
    if part=='test' and not (out/'fit_lock.json').exists():
        raise ValueError('Freeze the training and calibration policies first')
    dates=pd.date_range(*PHASE[part])
    for task in TASKS:
        target=dest/(task+'.npz')
        if target.exists():
            assert sha(target)==read(target.with_suffix('.json'))['sha256']
            continue
        a=dates.min()-pd.Timedelta(days=2);b=dates.max()-pd.Timedelta(days=1)
        f=obs(out,task,a,b,False)
        f[NUMERIC]=f[NUMERIC].apply(pd.to_numeric,errors='coerce')
        f['hour']=f.stamp.dt.floor('h')
        table=f.groupby('hour')[NUMERIC].last().reindex(pd.date_range(a,b+pd.Timedelta(hours=23),freq='h')).ffill(limit=6)
        # Match the original encoder's humidity, hPa, Kelvin, m/s and degrees.
        table['temp']=273.15+(table.tmpf-32)*5/9
        table['wind']=table.sknt*.514444
        raw=table[['relh','mslp','temp','wind','drct']]
        h=(dates-pd.Timedelta(days=1)).to_numpy()[:,None]+np.arange(24)*np.timedelta64(1,'h')
        x=raw.reindex(h.ravel()).to_numpy().reshape(-1,24,5)
        g,v=forecasts(out,task,dates)
        kwargs={} if part=='test' else dict(y=targets(out,task,part))
        np.savez_compressed(target,days=dates.to_numpy(),windows=x,context=g,extended=v,**kwargs)
        write(target.with_suffix('.json'),dict(sha256=sha(target),n=len(dates),complete_windows=int(np.isfinite(x).all((1,2)).sum()),
                                              complete_forecasts=int(np.isfinite(g).all(1).sum())))
        print(part,task,read(target.with_suffix('.json')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('part',choices=PHASE);p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args();(args.out/'sources').mkdir(exist_ok=True,parents=True);prepare(args.out,args.part)
