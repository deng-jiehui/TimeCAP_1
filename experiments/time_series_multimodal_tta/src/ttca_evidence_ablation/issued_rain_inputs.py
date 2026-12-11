"""Archive genuinely issued GFS MOS guidance and collect the frozen Dallas predictor blind."""
import argparse
import gzip
import io
import os
from pathlib import Path
import time
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from ablation_stats import RUNS, read, sha, write
from city_transfer_reader import PHYSICAL_TO_LOGICAL
from summary_range_external import real_scores, readers, sid
from summary_range_inputs import OUT as SEVEN
from weather_source_audit import CACHE, VARIABLES
from weather_summary_swap import frozen
from wind_field_reader import windows

OUT = RUNS/'timecap_issued_precip_mil6_ridge01_seed2026'
STATIONS = {'weather_ny':'KLGA','weather_hs':'KHOU','weather_sf':'KSFO','Dallas':'KDAL'}
FRESH = pd.date_range('2017-08-05',periods=90)
URL = 'https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py'


def protocol():
    OUT.mkdir(exist_ok=True)
    frozen(OUT/'protocol.json',dict(seed=2026,inputs=sha(__file__),sites=STATIONS,
        issue='GFS MOS previous day 12 UTC. Daily forecast origin 00 UTC. Use four non-overlapping six-hour forecasts ending at target day +6,+12,+18,+24 UTC. No observations in external features. Missing issue or missing subwindow uses original A0 fusion.',
        design='Retrospective seven-task diagnostic reuses exact 60/20/20 original calibration subsets and frozen skill eligibility (NY and Houston). Ineligible and non-weather tasks unchanged. Fit pooled eligible source prefix windows only, calendar purge; cutoffs and block lengths on separate calibration only. No official test. Prospective city Dallas selected as sole qualified city from both previously registered target cities. Calibrate its cutoff/block only on original Feb 1-April/May calibration; skip all previously scored May-Aug days, acquire blind original A0 and reader on Aug 5-Nov 2. Score all 90 including any missing guidance. Any missing outcome excluded explicitly after lock.',
        hypothesis='The day-level target is positive if at least one interval contains non-light rain. Local historical summaries lack pre-issued future forcing, and daily PoP forecasts measure any precipitation. Model the four opportunities for a qualifying event via a shared time-window logistic hazard and noisy-OR pool, trained from daily labels; center day-level A0 fused log odds enters each interval. No independence claim about actual weather. Forecast probability, quantity category, and snow/freezing probability enter each window.',
        comparisons='Locked primary versus original A0 and A0+same five-case reader. Additional calibrated local-only, probability-only forecast, full forecast-only (same hazard), maximum-window pooling, flat day-level logistic, and day-misaligned (one week older) guidance. Report both accuracy and macro-F1, per-site kappa, balanced accuracy, paired calendar-block intervals, exact McNemar. Report all ablations without post-hoc model selection, distinguish added-input gains from pooling and from A0 incremental value. Final decision cutoff chosen on independent calibration to maximize macro F1, ties by accuracy then proximity to .5. Three fixed underlying A0 weight seeds and ensemble, same actual reader outputs.',fresh=[str(FRESH[0].date()),str(FRESH[-1].date())],ridge=.01))


def archive():
    dest = OUT/'forecast'; dest.mkdir(exist_ok=True)
    for ds,station in STATIONS.items():
        if ds == 'Dallas':
            dates = pd.date_range('2017-02-01',FRESH[-1])
        else:
            with np.load(SEVEN/'inputs'/f'{ds}.npz') as z:
                dates = pd.to_datetime(z['day'],unit='D')
        begin = dates.min()-pd.Timedelta(days=8)
        end = dates.max()-pd.Timedelta(days=1)
        summaries = []
        for month in pd.period_range(begin,end,freq='M'):
            a=max(begin,month.start_time);b=min(end,month.end_time.floor('D'))
            opts=dict(station=station,model='GFS',year1=a.year,month1=a.month,day1=a.day,hour1=12,
                      year2=b.year,month2=b.month,day2=b.day,hour2=12)
            url=URL+'?'+urlencode(opts)
            target=dest/f'{station}_{month}.csv.gz'
            if not target.exists():
                for attempt in range(4):
                    try:
                        resp=requests.get(url,timeout=(12,60));resp.raise_for_status()
                        assert resp.content.startswith(b'runtime,ftime,model,')
                        break
                    except (requests.RequestException,AssertionError):
                        if attempt==3:raise
                        time.sleep(2**attempt)
                tmp=target.with_suffix('.part')
                tmp.write_bytes(gzip.compress(resp.content,mtime=0));tmp.replace(target)
            frame=pd.read_csv(target,parse_dates=['runtime','ftime'],low_memory=False)
            assert set(frame.station)=={station} and set(frame.model)=={'GFS'}
            runtime = frame.runtime
            delta=(frame.ftime-runtime).dt.total_seconds()/3600
            frame=frame[(runtime.dt.hour==12)&delta.isin([18,24,30,36])].copy()
            frame['station_id']=ds
            frame['target']=(frame.runtime.dt.normalize()+pd.Timedelta(days=1))
            frame['end_hour']=(frame.ftime-frame.target).dt.total_seconds()/3600
            # Some bulletins occur twice with identical forecast fields in the archive.
            # Warm-season MAV bulletins omit frozen-precipitation guidance.
            # A missing optional type forecast supplies zero solid-phase evidence.
            for field in ('pos','poz'):
                frame[field]=frame[field].fillna(0.) if field in frame else 0.
            frame=frame.drop_duplicates(['target','end_hour','p06','q06','pos','poz'])
            assert not frame.duplicated(['target','end_hour']).any()
            summaries.append(frame[['station_id','runtime','ftime','target','end_hour','p06','q06','pos','poz']])
            frozen(dest/f'{station}_{month}.json',dict(source=url,raw_gzip=sha(target)))
        all_rows=pd.concat(summaries).sort_values(['target','end_hour'])
        all_rows.to_csv(dest/f'{ds}.csv',index=False)
        print(ds,len(all_rows),'quarter-day forecasts',flush=True)


def fresh_inputs(physical):
    import torch
    os.environ['CUDA_VISIBLE_DEVICES']=str(PHYSICAL_TO_LOGICAL[physical]);torch.set_num_threads(1)
    city='Dallas';dest=OUT/'fresh';dest.mkdir(exist_ok=True)
    parts=[]
    with ZipFile(CACHE/'historical_hourly_weather.zip') as arc:
        for name in VARIABLES:
            with arc.open(name+'.csv') as f:
                table=pd.read_csv(f,usecols=['datetime',city],parse_dates=['datetime']).set_index('datetime')
            parts.append(windows(table.ffill(limit=6), FRESH-pd.Timedelta(days=1),[city]))
    x=np.concatenate(parts,axis=2).astype('float32')
    assert np.isfinite(x).all()
    ids=[sid(city,d) for d in FRESH]
    rows=dict(zip(ids,x))
    p,jobs=real_scores(dest/'ordinary',set(ids),rows,physical)
    replies=readers(dest/'ordinary',ids,jobs)
    np.savez_compressed(dest/'baseline.npz',ids=ids,actual=np.stack([p[i] for i in ids],axis=1),
                        reader=[replies[i]['prediction'] for i in ids])
    frozen(dest/'lock.json',dict(baseline=sha(dest/'baseline.npz'),receipts=sha(dest/'ordinary/ordinary_responses.jsonl'),
                                  summary=sha(dest/'ordinary/summaries.jsonl'),n=len(ids)))


def truth():
    assert (OUT/'fresh_decisions.json').exists()
    hours=pd.DatetimeIndex((FRESH.values[:,None]+np.arange(24)*np.timedelta64(1,'h')).ravel())
    rows=set(((hours-pd.Timestamp('2012-10-01 12:00'))/pd.Timedelta(hours=1)).astype(int)+1)
    with ZipFile(CACHE/'historical_hourly_weather.zip') as arc,arc.open('weather_description.csv') as file:
        frame=pd.read_csv(file,usecols=['datetime','Dallas'],skiprows=lambda i:i>0 and i not in rows,
                          parse_dates=['datetime']).set_index('datetime')
    assert frame.index.equals(hours)
    labels=frame.Dallas.str.strip().str.lower()
    good=labels.notna().to_numpy().reshape(-1,24).all(1)
    rain=(labels.str.contains('rain',regex=False,na=False)&labels.ne('light rain')).to_numpy().reshape(-1,24).any(1)
    return pd.Series(rain[good].astype(int),index=[sid('Dallas',d) for d in FRESH[good]])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage',choices=['forecast','fresh'],required=True)
    cli.add_argument('--physical-gpu',choices=range(4),type=int,default=0)
    args=cli.parse_args()
    protocol()
    start=time.monotonic()
    if args.stage=='forecast':archive()
    else:fresh_inputs(args.physical_gpu)
    write(OUT/(args.stage+'_runtime.json'),dict(seconds=time.monotonic()-start))
