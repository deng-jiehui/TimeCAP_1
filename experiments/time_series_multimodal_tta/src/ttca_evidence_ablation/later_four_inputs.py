"""Post-benchmark daily market closes and versioned weekly surveillance windows."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import time

import numpy as np
import pandas as pd
import requests

from ablation_stats import RUNS, read, sha, write
from all_sources_data import sunday

OUT = Path(os.environ.get('TIMECAP_LATER_FOUR_RUN', RUNS/'timecap_later_four_k32_w075_2024w40_seed2026'))
RAW = OUT/'sources'
API = 'https://api.delphi.cmu.edu/epidata/'
SIGNALS = ('deaths_flu_incidence_num','deaths_pneumonia_notflu_incidence_num','deaths_allcause_incidence_num')
MARKETS = ('^GSPC','^VIX','^N225','^FTSE','GC=F','CL=F','EURUSD=X','JPY=X','CNY=X')
PERIOD = ('2024-10-01','2025-09-30')
DOMAINS = ('finance','healthcare_positive','healthcare_mortality')


def fetch(name, url, params=None):
    path = RAW/name
    meta = path.with_suffix(path.suffix+'.source.json')
    if not meta.exists():
        for retry in range(5):
            try:
                response = requests.get(url,params=params,headers={'User-Agent':'Mozilla/5.0'},timeout=(10,45))
                response.raise_for_status()
                if path.suffix=='.json':
                    obj=response.json()
                    if 'result' in obj and obj['result'] not in (1,-2):
                        raise ValueError(str(obj)[:250])
                path.write_bytes(response.content)
                write(meta,dict(url=response.url,sha=sha(path),params=params))
                break
            except (ValueError, requests.RequestException):
                if retry==4:raise
                time.sleep(2**retry)
    assert sha(path)==read(meta)['sha'] and read(meta)['params']==params
    return path


def day_of(code):
    return sunday(int(code)//100,int(code)%100)


def save(domain, dates, windows, context, issued, end):
    ids=np.array([f'{domain}_{d:%Y%m%d}' for d in dates])
    assert len(set(ids))==len(dates) and len(ids)>0
    np.savez_compressed(OUT/(domain+'_inputs.npz'),ids=ids,days=np.asarray(dates,dtype='datetime64[D]'),
        windows=np.stack(windows),context=np.stack(context),issued=np.asarray(issued,dtype='datetime64[ns]'),
        window_end=np.asarray(end,dtype='datetime64[D]'))
    print(domain,len(ids),flush=True)


def market_panel():
    def ticker(i):
        t=MARKETS[i]
        path=fetch('market_'+str(i)+'.json','https://query1.finance.yahoo.com/v8/finance/chart/'+quote(t,safe=''),
            dict(period1=int(pd.Timestamp('2024-06-01',tz='UTC').timestamp()),period2=int(pd.Timestamp('2025-10-02',tz='UTC').timestamp()),interval='1d'))
        obj=read(path)['chart']['result'][0]
        assert obj['meta']['symbol'] in (t, {'JPY=X':'USDJPY=X'}.get(t,t))
        days=pd.to_datetime(obj['timestamp'],unit='s',utc=True).tz_convert(obj['meta']['exchangeTimezoneName']).tz_localize(None).normalize()
        return pd.Series(obj['indicators']['quote'][0]['close'],index=days,name=t).dropna()
    with ThreadPoolExecutor(3) as ex:
        cols=list(ex.map(ticker,range(len(MARKETS))))
    # Non-US sessions can occur on US holidays; fill on the union before selecting US sessions.
    return pd.concat(cols,axis=1).sort_index().ffill().loc[cols[0].index].dropna()


def finance():
    f=market_panel()
    tables=[]
    for name in ('VIX9D','VIX3M'):
        p=fetch(name+'.csv','https://cdn.cboe.com/api/global/us_indices/daily_prices/'+name+'_History.csv')
        tables.append(pd.read_csv(p,parse_dates=['DATE']).set_index('DATE').CLOSE.rename(name))
    g=pd.concat(tables,axis=1).dropna().sort_index()
    g=np.log(g[g.min(axis=1)>0])
    c=np.column_stack([g,g.iloc[:,0]-g.iloc[:,1],g.iloc[:,0].diff()])
    dates=f.loc[slice(*PERIOD)].index
    windows=[];ctx=[];issue=[];ends=[]
    for day in dates:
        i=f.index.get_loc(day)
        w=f.iloc[i-20:i]
        assert len(w)==20 and w.index[-1]<day
        date=w.index[-1];j=g.index.searchsorted(date,side='left')-1
        assert g.index[j]<date
        windows.append(w.to_numpy());ends.append(date);issue.append(g.index[j])
        ctx.append(c[j] if date-g.index[j]<=pd.Timedelta(days=7) else np.full(4,np.nan))
    save('finance',dates,windows,ctx,issue,ends)


def epi(endpoint, name, **params):
    p=fetch(name+'.json',API+endpoint+'/',params)
    d=read(p)
    if d.get('result')==-2:return pd.DataFrame()
    assert d['result']==1
    return pd.DataFrame(d['epidata'])


def mortality_vintages():
    # Narrow issue ranges avoid API truncation; the same old observation may be revised.
    def download(arg):
        s,year,start=arg
        end=min(start+3,52 if year==2024 else 40)
        key=f'{year}{start:02d}-{year}{end:02d}'
        return epi('covidcast',s+'_'+key,data_source='nchs-mortality',signal=s,time_type='week',
                   geo_type='nation',geo_value='us',time_values='202407-202540',issues=key)
    work=[(s,y,k) for s in SIGNALS for y in (2024,2025) for k in range(25 if y==2024 else 1,53 if y==2024 else 41,4)]
    with ThreadPoolExecutor(3) as ex:
        frames=list(ex.map(download,work))
    assert all(len(f)<10000 for f in frames)
    allrows=pd.concat(frames,ignore_index=True).dropna(subset=['value'])
    allrows['day']=allrows.time_value.map(day_of)
    # Use a snapshot only AFTER the entire stated issue week has elapsed.
    allrows['release']=allrows.issue.map(day_of)+pd.Timedelta(days=6)
    return allrows


def health(domain):
    ili=epi('fluview','ili',regions='nat',epiweeks='202402-202540',lag=1)
    ili['release']=pd.to_datetime(ili.release_date)
    if domain.endswith('positive'):
        f=epi('fluview_clinical','clinical_lag1',regions='nat',epiweeks='202402-202540',lag=1)
        f['release']=pd.to_datetime(f.release_date);f['day']=f.epiweek.map(day_of)
        cols=['total_specimens','total_a','total_b','percent_positive','percent_a','percent_b']
    else:
        f=mortality_vintages()
    days=[];xs=[];gs=[];stamps=[];ends=[];excluded=[]
    for d in pd.date_range(*PERIOD,freq='W-SUN'):
        a=f[(f.release<d)&(f.day<d)].sort_values('release')
        if domain.endswith('positive'):
            values=a.drop_duplicates('day',keep='last').set_index('day')[cols].sort_index()
        else:
            values=a.drop_duplicates(['day','signal'],keep='last').pivot(index='day',columns='signal',values='value').reindex(columns=SIGNALS).dropna()
            values['pi']=100*(values.iloc[:,0]+values.iloc[:,1])/values.iloc[:,2]
        w=values.tail(20)
        if len(w)!=20 or (w.index.to_series().diff().dropna()!=pd.Timedelta(weeks=1)).any() or d-w.index[-1]>pd.Timedelta(weeks=8):
            excluded.append(str(d.date()));continue
        past=ili[ili.release<d].sort_values('epiweek').drop_duplicates('epiweek').tail(4)
        v=past.wili.to_numpy()
        good=len(v)==4 and (d-past.release.iloc[-1]).days<=21
        gs.append([v[-1],v[-1]-v[-2],v[-1]-v[0]] if good else [np.nan]*3)
        stamps.append(past.release.max());xs.append(w.to_numpy(float));ends.append(w.index[-1]+pd.Timedelta(days=6));days.append(d)
    write(OUT/(domain+'_excluded.json'),excluded)
    save(domain,days,xs,gs,stamps,ends)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('domain',choices=DOMAINS);d=p.parse_args().domain
    finance() if d=='finance' else health(d)
