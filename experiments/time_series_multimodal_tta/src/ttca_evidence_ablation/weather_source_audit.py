"""Reconstruct released weather inputs and labels on train and used calibration dates."""
import argparse
import csv
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ablation_stats import MANIFEST, ROOT, sha, write
from pressure_omission import SOURCE, read_pickle

CACHE = ROOT/'experiments/time_series_multimodal_tta/cache/weather_source_audit'
CITIES = {'ny':('New York','NYC'), 'sf':('San Francisco','SFO'), 'hs':('Houston','HOU')}
VARIABLES = ['humidity','pressure','temperature','wind_speed','wind_direction']
URL = 'https://api.kaggle.com/v1/datasets/download/selfishgene/historical-hourly-weather-data'
STATIONS = ('https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=NYC&station=SFO&station=HOU'
            '&data=wxcodes&data=relh&year1=2015&month1=11&day1=6&year2=2016&month2=5&day2=13'
            '&tz=Etc%2FUTC&format=onlycomma&latlon=yes&elev=no&missing=M&trace=T&report_type=3&report_type=4')


def counts(gold, pred):
    gold, pred = np.asarray(gold,bool), np.asarray(pred,bool)
    assert gold.shape == pred.shape
    return dict(n=len(gold),gold_rain=int(gold.sum()),predicted_rain=int(pred.sum()),
                false_rain=int((~gold & pred).sum()),missed_rain=int((gold & ~pred).sum()),
                mismatches=int((gold!=pred).sum()))


def read_source(archive):
    names=[name for name,station in CITIES.values()]
    with zipfile.ZipFile(archive) as z:
        frames = {k:pd.read_csv(z.open(k+'.csv'),usecols=['datetime',*names],parse_dates=['datetime'],
                                index_col='datetime') for k in [*VARIABLES,'weather_description']}
        coords = pd.read_csv(z.open('city_attributes.csv')).set_index('City')
    for frame in frames.values():
        assert frame.index.equals(pd.date_range(frame.index[0],frame.index[-1],freq='h'))
    return frames,coords


def airport(a,station):
    frame=a[a.station==station].copy()
    frame['wet']=frame.wxcodes.fillna('').map(lambda s:any('RA' in code and code!='-RA' for code in s.split()))
    frame['broad']=frame.wxcodes.fillna('').map(lambda s:any('RA' in code for code in s.split()))
    frame['hour']=frame.valid.dt.floor('h')
    return frame.groupby(frame.valid.dt.normalize()).agg(wet=('wet','max'),broad=('broad','max'),
                                                         hours=('hour','nunique'),reports=('station','size'))


def audit_city(city,source,coords,stations,manifest):
    name,station=CITIES[city]
    raw=ROOT/'dataset/weather'
    indices=np.asarray(read_pickle(raw/'indices.pkl'))
    dates=np.array(read_pickle(raw/'dates.pkl'),dtype='datetime64[D]')
    frame=np.asarray(read_pickle(raw/f'time_series_{city}.pkl'))
    labels=np.asarray(read_pickle(raw/f'rain_{city}.pkl'))
    pos={int(k):i for i,k in enumerate(indices)}
    with np.load(SOURCE/f'weather_{city}.npz') as b:
        rows={'train':b['train_ids'],'development':b['val_ids'][b['calibration']]}
    result={'coordinates':coords.loc[name,['Latitude','Longitude']].to_dict(),'station':station,
            'raw_last_valid_hour':{k:str(s[name].last_valid_index()) for k,s in source.items()},'splits':{}}
    air=airport(stations,station)
    records=[]
    for split,ids in rows.items():
        assert all(manifest[key]==('train' if split=='train' else 'val') for key in ids)
        starts=np.array([int(key.rsplit('_',1)[-1]) for key in ids])
        day_index=np.array([pos[k]+1 for k in starts])
        assert np.all(indices[day_index]==starts+24)
        gold=labels[day_index].astype(bool)
        input_days=pd.DatetimeIndex(dates[starts])
        target_days=pd.DatetimeIndex(dates[starts+24])
        assert target_days.equals(input_days+pd.Timedelta(days=1))
        assert input_days.equals(pd.date_range(input_days[0],periods=len(ids),freq='D'))
        ix=pd.date_range(input_days[0],periods=len(ids)*24,freq='h')
        flat=frame[(starts[:,None]+np.arange(24)).ravel()]
        numbers={}
        for j,k in enumerate(VARIABLES):
            series=source[k][name]
            values=series.ffill().loc[ix].to_numpy()
            numbers[k]=dict(missing_before_fill=int(series.loc[ix].isna().sum()),
                            max_absolute_error=float(np.max(abs(values-flat[:,j]))),
                            mismatched_values=int(np.sum(~np.isclose(values,flat[:,j],rtol=1e-9,atol=1e-9))))
        target_hours=ix+pd.Timedelta(days=1)
        desc=source['weather_description'][name].loc[target_hours]
        text=desc.fillna('').str.strip().str.lower()
        has_rain=text.str.contains('rain',regex=False)
        strict=(has_rain & text.ne('light rain')).to_numpy().reshape(-1,24).any(1)
        broad=has_rain.to_numpy().reshape(-1,24).any(1)
        stats=dict(first=str(target_days[0].date()),last=str(target_days[-1].date()),
                   numeric=numbers,missing_description_hours=int(desc.isna().sum()),
                   reconstructed=counts(gold,strict),any_rain_word=counts(gold,broad))
        station_days=None
        if split=='development':
            station_days=air.reindex(target_days)
            assert station_days.notna().all().all()
            complete=station_days.hours==24
            stats['station_proxy']=counts(gold,station_days.wet)
            stats['station_any_ra']=counts(gold,station_days.broad)
            stats['station_proxy_complete_hours_only']=counts(gold[complete],station_days.wet[complete])
            stats['station_observed_hours_min']=int(station_days.hours.min())
        result['splits'][split]=stats
        for i,key in enumerate(ids):
            airport_value='' if station_days is None else int(station_days.wet.iloc[i])
            records.append((city,split,key,str(target_days[i].date()),int(gold[i]),int(strict[i]),int(broad[i]),airport_value))
    return result,records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=CACHE/'historical_hourly_weather.zip')
    p.add_argument('--stations',type=Path,default=CACHE/'iem_20151106_20160512.csv')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    start=time.monotonic()
    source,coords=read_source(args.archive)
    stations=pd.read_csv(args.stations,parse_dates=['valid'])
    manifest={r['sample_id']:r['protocol_split'] for r in json.loads(MANIFEST.read_text())['samples']}
    results,rows={},[]
    for c in CITIES:
        results[c],items=audit_city(c,source,coords,stations,manifest)
        rows.extend(items)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'daily.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['city','split','sample_id','target_day','released','reconstructed','any_rain_word','station_proxy'])
        w.writerows(rows)
    write(args.output/'audit.json',dict(cities=results,code=sha(__file__),manifest=sha(MANIFEST),
        inputs=[dict(path=str(path),url=url,sha256=sha(path)) for path,url in [(args.archive,URL),(args.stations,STATIONS)]],
        coverage_note='Only source non-null timestamp endpoints checked beyond development; no model scored.',
        station_rule='UTC routine and special reports, any token containing RA except exact -RA; absent code gives no reported event',
        rule='any target-day source description containing rain except exact light rain; no description supplies no positive evidence',
        seconds=time.monotonic()-start))


if __name__=='__main__':
    main()
