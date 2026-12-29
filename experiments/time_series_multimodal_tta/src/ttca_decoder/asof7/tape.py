"""Public price observations ending strictly before the last US cash session closed.

HistData clock is fixed EST (UTC-5), not America/New_York. A quote is admitted
only after the entire stamped minute plus a five-minute dissemination buffer.
"""
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from bias_calendar import tokyo_open
from ground_reader import sha


def clock(d):
    ny=pd.DatetimeIndex(d.raw.cut.astype('datetime64[D]'))
    month,day=ny.month,ny.day
    # Also protect the known 13:00 US market half days. Earlier cutoffs never admit later prints.
    short=((month==11)&(ny.weekday==4)&(day>=23)&(day<=29))|((month==7)&(day==3))|((month==12)&(day==24))
    last=(ny+pd.to_timedelta(np.where(short,13,16),unit='h'))
    utc=last.tz_localize('America/New_York').tz_convert('UTC').tz_localize(None)
    assert (utc<pd.to_datetime(d.dates)).all()
    prev=ny.values.astype('datetime64[D]')
    back=prev[:,None]-np.arange(14).astype('timedelta64[D]')
    open_days=tokyo_open(back)
    assert open_days.any(1).all()
    jp=back[np.arange(len(ny)),open_days.argmax(1)]
    # Tokyo cash closed at 15:00 JST through 2023. Use only the last completed session.
    local=pd.DatetimeIndex(jp)+pd.Timedelta(hours=6)
    assert (local<utc).all()
    start=(ny+pd.Timedelta(hours=9,minutes=30)).tz_localize('America/New_York').tz_convert('UTC').tz_localize(None)
    return utc,start,local


def series(out,code,last,log):
    frames=[]
    for year in range(2019,last.year+1):
        path=out/'inputs'/'minute'/f'{code}_{year}.zip'
        rec=json.loads(path.with_suffix('.json').read_text())
        assert rec['sha256']==sha(path) and rec['clock']=='EST (UTC-5 year round)'
        with ZipFile(path) as archive,archive.open(rec['key']) as f:
            df=pd.read_csv(f,sep=';',header=None,usecols=[0,4],names=['minute','price'])
        # Construct seconds directly from numeric date and clock, never infer daylight savings.
        time=pd.to_numeric(df.minute.str.replace(' ','',regex=False)).to_numpy('int64')
        stamp=pd.to_datetime(time//1000000,format='%Y%m%d')
        mins=60*((time//10000)%100)+((time//100)%100)
        assert (time%100==0).all()
        close=stamp+pd.to_timedelta(mins+5*60+1,unit='m')
        value=pd.Series(df.price.to_numpy(float),index=close)
        frames.append(value[(value>0)&(close<=last)])
        log[path.stem]=dict(sha256=rec['sha256'],url=rec['url'])
    f=pd.concat(frames).sort_index(kind='stable')
    return f[~f.index.duplicated(keep=False)]


def readings(out,d,code,log):
    finish,opening,tokyo=clock(d)
    buffer=pd.Timedelta(minutes=5)
    end=(finish-buffer).values
    px=series(out,code,finish.max()-buffer,log)
    values=px.values
    stamps=px.index.values
    def at(points,age_cap):
        pos=np.searchsorted(stamps,points,side='right')-1
        assert pos.min()>=0
        age=(points-stamps[pos])/np.timedelta64(1,'m')
        assert age.min()>=0 and (stamps[pos]<=end.reshape((len(end),)+(1,)*(points.ndim-1))).all()
        return np.where(age<=age_cap,values[pos],np.nan),age
    last,age=at(end,120)
    tok,lag=at(tokyo.values,60)
    start,_=at(opening.values,45)
    short,_=at(end-np.timedelta64(60,'m'),30)
    grid=end[:,None]-np.arange(0,12*60+1,5)[::-1].astype('timedelta64[m]')
    sampled,_=at(grid,10)
    step=100*np.diff(np.log(sampled),axis=1)
    have=np.isfinite(step).sum(1)
    rv=np.sqrt(np.nansum(step**2,axis=1))
    rv[have<50]=np.nan
    hi=np.where(np.isfinite(sampled),sampled,-np.inf).max(1)
    lo=np.where(np.isfinite(sampled),sampled,np.inf).min(1)
    span=100*np.log(np.divide(hi,lo,out=np.full(hi.shape,np.nan),where=have>0))
    def move(old):return 100*np.log(last/old)
    x=np.c_[move(tok),move(start),move(short),rv,span,np.minimum(age,240.)/60.,
            np.where((have>0)&(hi>lo),(last-lo)/np.maximum(.0001,hi-lo),np.nan)]
    log[code]=dict(origin='last NY close in UTC, 13:00 on half days',bid='fixed UTC-5, end of minute',
        lead_minutes_min=int(5+age.min()),max_minutes_needed=int(5+age.max()),fresh=int(np.isfinite(last).sum()),
        tokyo=int(np.isfinite(tok).sum()),observations=len(x),clock='last completed cash close 06:00 UTC')
    return x,last,tok


def track(out,d,log):
    japan,jend,jstart=readings(out,d,'JPXJPY',log)
    us,uend,_=readings(out,d,'SPXUSD',log)
    fx,_,_=readings(out,d,'USDJPY',log)
    # Quoted and cash indices can have different levels. Treat this difference as basis.
    close=d.x[:,-1,2]
    basis=100*np.log(jstart/close)
    net=100*np.log(jend/close)
    assert np.nanmedian(np.abs(basis[:d.m]))<3.
    assert np.nanmedian(np.abs(100*np.log(uend[:d.m]/d.x[:d.m,-1,0])))<3.
    return dict(fresh=np.c_[japan,net,basis],cross=np.c_[us,fx])
