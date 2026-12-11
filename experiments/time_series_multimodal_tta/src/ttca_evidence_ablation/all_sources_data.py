"""Matched seven-task development audit: archive releases, construct calendars, and seal the split."""
from pathlib import Path
import argparse
import datetime as dt
import gzip
import hashlib
import io
import pickle
import time
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests

from ablation_stats import DATASETS,ROOT,RUNS,read,sha,write
from a0_final_train import SOURCE
from alert_pair_seven import original_dates
from issued_rain_inputs import URL,STATIONS
from summary_range_inputs import OUT as BASE
from weather_summary_swap import frozen

OUT=RUNS/'timecap_all_sources_k8_alpha05_ridge1_seed2026'
RAW=OUT/'sources'
MOS=RUNS/'timecap_issued_precip_mil6_ridge01_seed2026'/'forecast'


def fetch(url):
    for i in range(4):
        try:
            resp=requests.get(url,timeout=(12,50))
            resp.raise_for_status()
            return resp.content
        except requests.RequestException:
            if i==3:raise
            time.sleep(2**i)


def cache(url,name):
    path=RAW/name
    if not path.exists():
        b=fetch(url)
        tmp=path.with_suffix('.partial')
        tmp.write_bytes(b);tmp.replace(path)
    frozen(RAW/(name+'.source.json'),dict(url=url,digest=sha(path)))
    return path


def sunday(year,week):
    jan4=pd.Timestamp(year=int(year),month=1,day=4)
    return jan4-pd.Timedelta(days=(jan4.dayofweek+1)%7)+pd.Timedelta(weeks=int(week)-1)


def raw_info(ds):
    if ds.startswith('weather'):return None
    path=ROOT/'dataset'/('finance/time_series.pkl' if ds.startswith('finance') else 'healthcare/time_series_'+ds.split('_')[1]+'.pkl')
    with path.open('rb') as f:raw=pickle.load(f)
    if ds.startswith('finance'):return pd.DatetimeIndex(raw[:,0]),raw
    dates=[]
    for key in raw[:,0]:
        year,week=key.split();week=int(week)
        if '-' in year:year=int(year[:4])+int(week<40)
        dates.append(sunday(int(year),week))
    return pd.DatetimeIndex(dates),raw


def calendar(ds,ids,raw=None):
    if ds.startswith('weather'):
        day=original_dates(ids)
        return pd.DataFrame(dict(id=ids,day=day,origin=day,latest_input=day-pd.Timedelta(hours=1),clean=True,contiguous=True))
    clock,data=raw if raw is not None else raw_info(ds)
    pos=np.array([int(key.rsplit('_',1)[1]) for key in ids])
    mat=clock.to_numpy()[pos[:,None]+np.arange(20)]
    target=clock[pos+20]
    # For finance, use the last input date as cut and use US closes strictly before that date.
    origin=clock[pos+19] if ds.startswith('finance') else target
    clean=mat.max(1)<target.to_numpy()
    contiguous=np.all(np.diff(mat,axis=1)==np.timedelta64(7,'D'),axis=1) if ds.startswith('health') else np.ones(len(ids),bool)
    return pd.DataFrame(dict(id=ids,day=target,origin=origin,latest_input=mat.max(1),clean=clean,contiguous=contiguous))


def panels(ds):
    with np.load(SOURCE/f'{ds}.npz') as z,np.load(BASE/'inputs'/f'{ds}.npz') as old:
        bank=z['train_ids'];ids=old['ids'];np.testing.assert_array_equal(z['val_ids'][z['calibration']],ids)
        raw=raw_info(ds);a=calendar(ds,bank,raw);b=calendar(ds,ids,raw)
        b['zpos']=np.arange(len(b));a['zpos']=np.arange(len(a))
        # Explicitly remove late local observations and retrospective gaps before fitting or scoring.
        valid=b.clean & b.contiguous
        if ds=="healthcare_mortality":
            # These 37 queries are rebuilt from time-stamped CDC reports under mortality/protocol.json.
            valid=np.ones(len(b),bool)
        b=b[valid].sort_values('day').reset_index(drop=True)
        n=(len(b)+1)//2
        assert n>=3 and b.day.is_unique
        cal=b.iloc[:n].copy();ev=b.iloc[n:].copy()
        tr=a[a.clean&a.contiguous&(a.day<cal.origin.min()-pd.Timedelta(days=28 if ds.startswith('health') else 1))].sort_values('day').tail(3*n).copy()
        assert tr.day.max()<cal.origin.min() and cal.day.max()<ev.origin.min()+pd.Timedelta(days=1)
        tr['y']=z['train_y'][tr.zpos];cal['y']=old['y'][cal.zpos]
        return tr,cal,ev


def plan():
    OUT.mkdir(exist_ok=True);RAW.mkdir(exist_ok=True)
    frozen(OUT/'protocol.json',dict(seed=2026,alpha=.05,k=8,lambda_vote=.05,C=1,
        scope='Seven original tasks, identical actual five-case replies and three A0 seeds. Historical original calibration archive only. Split earliest three units of earlier training IDs, first half of admissible archived calibration for independent calibration, second half for scored replay (nominal 60/20/20). No old locked select or official test. Clip to causally valid and contiguous clinical windows; report original release order separately. Archival A0 early-stopped on original validation; report retrospective limits.',
        summary='Original eight historical candidates and fixed 95% order statistic; finite cutoff needs at least 19 observations. Test full procedure individually on every task, original gated policy also reported. For calibration or skill failures regard active calculations as negative-control diagnostics only. No choices based on them.',
        outlook='Issue-available domain evidence. Weather: actual GFS MOS 4x6h, local 12Z cycle before day. Finance: Cboe VIX9D and VIX3M, last close strictly before last input market date, use log levels, slope and one-day change. Healthcare: timestamped original national outpatient ILI surveillance and lagged trend as shared primary proxy; independently audit actual US COVIDhub model forecasts of respiratory cases/deaths for the upcoming target week. Never interpret these as same-target influenza forecasts. Features fixed before scoring.',
        evaluation='Universal external-only ridge multinomial logistic head C=1 fit on earlier labels, standardize using fit only. Primary active fusion fixed equal probability blend of actual local A0 with external model, then same .05 reader vote; external-only, local-only, and stale fixed head as controls. Domain-appropriate healthcare target and label mapping verified on fit. Report original gated and all-active descriptive results, avoid method selection on failed skills; estimates per task with joint time-block intervals and exact McNemar. Exact previous weather risk architecture additionally tested in all three cities. Fixed controls independently of outcomes.'))


def common_data():
    for symbol in ('VIX9D','VIX3M'):
        cache('https://cdn.cboe.com/api/global/us_indices/daily_prices/'+symbol+'_History.csv',symbol+'.csv')
    cache('https://api.delphi.cmu.edu/epidata/fluview/?regions=nat&epiweeks=201401-202230&lag=1','ili.json')
    url='https://www.cdc.gov/flu/weekly/weeklyarchives2021-2022/data/NCHSData30.csv'
    cache(url,'nchs_week30.csv')


def weather(ds):
    tr,cal,ev=panels(ds);days=pd.concat([tr,cal,ev]).day
    start=days.min()-pd.Timedelta(days=9);end=days.max()-pd.Timedelta(days=1)
    frames=[];station=STATIONS[ds]
    for m in pd.period_range(start,end,freq='M'):
        a=max(start,m.start_time);b=min(end,m.end_time.normalize())
        opts=dict(station=station,model='GFS',year1=a.year,month1=a.month,day1=a.day,hour1=12,
                  year2=b.year,month2=b.month,day2=b.day,hour2=12)
        url=URL+'?'+urlencode(opts);name=f'{station}_{m}_{a.day}_{b.day}.csv.gz';path=RAW/name
        if not path.exists():
            old=MOS/f'{station}_{m}.json'
            if old.exists() and read(old)['source']==url:blob=old.with_suffix('.csv.gz').read_bytes()
            else:
                data=fetch(url)
                assert data.startswith(b'runtime,ftime,model,')
                blob=gzip.compress(data,mtime=0)
            temp=path.with_suffix('.partial');temp.write_bytes(blob);temp.replace(path)
        frozen(RAW/(name+'.source.json'),dict(url=url,digest=sha(path)))
        f=pd.read_csv(path,parse_dates=['ftime','runtime'],low_memory=False)
        assert set(f.station)=={station}
        delta=(f.ftime-f.runtime).dt.total_seconds()/3600
        f=f[(f.runtime.dt.hour==12)&delta.isin([18,24,30,36])].copy()
        for col in ('pos','poz'):f[col]=f[col].fillna(0) if col in f else 0.
        f['day']=f.runtime.dt.normalize()+pd.Timedelta(days=1)
        f['quarter']=(f.ftime-f.day).dt.total_seconds()/3600
        f=f[['day','runtime','quarter','p06','q06','pos','poz']].drop_duplicates()
        assert not f.duplicated(['day','quarter']).any()
        frames.append(f)
    pd.concat(frames).to_csv(RAW/(ds+'.csv'),index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['common','weather'],required=True);args=p.parse_args()
    plan()
    if args.stage=='common':common_data()
    else:
        for ds in DATASETS:
            if ds.startswith('weather'):weather(ds)
