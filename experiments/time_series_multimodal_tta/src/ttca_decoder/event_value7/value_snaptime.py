"""Audit a time zone with overlapping pre-calibration SPY returns. Do not use targets to infer a clock."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_data import CACHE
from value_sources import SESSION,save,hashkey
from urllib.parse import urlsplit
from zipfile import ZipFile
from contextlib import contextmanager
from fcntl import flock,LOCK_EX,LOCK_NB
from datetime import datetime,timezone
import csv,json,re,os,time,io
from value_public_tape import AREA,LOCAL,HOME,PART,SOURCES,archive,signature,stream
from value_tickbook import timeline,aligned,load as tape,OFFSET,RESOLUTION,LAG,MINUTE,PAUSE,file as tape_file
from value_teacherlog import feed as quotes
from zoneinfo import ZoneInfo
import value_public_tape,value_tickbook,sqlite3
from datetime import timedelta
from value_tapetime import (DAYS,MINIMUM,H,LENGTH,LAGGED,RESERVE,LOCAL_ZONE,REFERENCE,TAG,CLOCK,
    clock,minute,load_ as series)
from value_forumposts import (FINAL,DATABASE,SIGNED,QUALIFIED,DELAY,connection,reports as posts)
from value_partition import load as features,mark as aligned_stamp
import value_forumposts,value_tapetime
from value_screens import open_source,NOTE
import value_screens,pandas as pd
from value_barview import open_,date_,data_ as volumes
import value_barview

ARCHIVE=AREA/'synchronized'
SAVED=LOCAL/'minutes.npz'
BUFFER=10*MINUTE
FAST=MINUTE
ELAPSED=12
COLUMNS=('id','local','ES','NQ','RTY','SPY','QQQ','IWM','AAPL','MSFT','NVDA','XLK','XLF',
         'XLP','XLY','XTN','HYG','omit1','omit2','ES_volume','TLT','TLT_volume')
KEEP=tuple(x for x in COLUMNS if x not in ('id','local','omit1','omit2'))
IGNORED={'***','****'}
CUTOFF=1609459200
LAGS=(-7200,-3600,-300,0,300,3600,7200)
OFFSET_LABEL='America/New_York'
TARGET='SPY'
DAILY_WINDOWS=(9*60,16*60+5)


def unpack(m,block,limit):
    a=pd.read_csv(block,header=None,names=list(COLUMNS),index_col=False,engine='c',
                encoding='utf-8-sig',skiprows=int(m['header'].startswith('ID,')),low_memory=False)
    if len(a)==0:return None
    cols=a['local'].astype(str)
    ok=cols.str.match(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(\.\d+)?$')
    if not ok.all():
        print(m['label'],'unreadable or embedded headers',int((~ok).sum()),cols.loc[~ok].iloc[0][:28],flush=True)
        assert ok.mean()>.95
        a=a.loc[ok];cols=cols.loc[ok]
    local=pd.to_datetime(cols.str.slice(stop=19),format='%Y-%m-%d %H:%M:%S',errors='raise')
    frac=pd.to_numeric(cols.str.slice(start=19),errors='coerce').fillna(0.).to_numpy()
    # Round a subsecond stamp upwards. Ignore off-market hours, including both DST transitions.
    minute=(local.dt.hour*60+local.dt.minute)
    eligible=(minute>=DAILY_WINDOWS[0])&(minute<=DAILY_WINDOWS[1])&(local.dt.dayofweek<5)
    real=local.loc[eligible].dt.tz_localize(OFFSET_LABEL,ambiguous='raise',nonexistent='raise').dt.tz_convert('UTC')
    stamp=(real.to_numpy(dtype='datetime64[s]').astype('int64')+(frac[eligible]>0).astype(int))
    view=a.loc[eligible,list(KEEP)].apply(pd.to_numeric,errors='coerce')
    view.index=stamp
    view=view.loc[(stamp+BUFFER<limit)].sort_index(kind='stable')
    view=view.where((view>0.)&np.isfinite(view))
    # Keep one raw snapshot per minute, not the independent last nonmissing quote of each security.
    buckets=(view.index.to_numpy()+FAST-1)//FAST*FAST
    good=(buckets-view.index.to_numpy()<=ELAPSED)&~pd.Index(buckets).duplicated(keep='last')
    return view[good]


def inspect(a):
    times=a.index.to_numpy()
    v=a[TARGET].to_numpy()
    assert np.all(np.diff(times)>0)
    y=series()
    t=y['time'];new=y['price'][:,3]
    old=np.r_[np.nan,new[:-1]]
    xt=np.log(new/old)
    summer=np.asarray([int(clock(s).dst().total_seconds()>0) for s in t])
    within=np.asarray([603<=minute(s)<=887 for s in t])
    out={}
    for phase in (0,1):
        ids=(summer==phase)&(t<CUTOFF)&within&np.r_[False,np.diff(t)==LENGTH]
        stats={}
        for offset in LAGS:
            u=t[ids]+LENGTH+offset
            i=np.searchsorted(times,u,side='right')-1
            j=np.searchsorted(times,u-LENGTH,side='right')-1
            keep=(j>=0)&(u-times[i]<=ELAPSED)&(u-LENGTH-times[j]<=ELAPSED)
            down=np.log(v[i]/v[j])
            yes=keep&np.isfinite(down)
            x=xt[ids][yes];z=down[yes]
            if len(x)<10:continue
            stats[str(offset)]=dict(n=len(x),rho=float(np.corrcoef(z,x)[0,1]),
                      mean_abs_bp=float(np.abs(z-x).mean()*1e4))
        out[str(phase)]=stats
    return out


def pack():
    tic=monotonic();end=int(timeline().max())
    frames=[]
    with open_source()as (z,m):
        for i,row in enumerate(m):
            q=LOCAL/'minutes'/str(row['crc'])
            note=q.with_suffix('.json');f=q.with_suffix('.npz')
            import inspect as introspection
            spec=dict(member=row,cut=end,columns=list(COLUMNS),keep=list(KEEP),buffer=BUFFER,elapsed=ELAPSED,
                      interval=FAST,window=list(DAILY_WINDOWS),zone=OFFSET_LABEL,convert=digest(introspection.getsource(unpack)))
            if not note.exists():
                with z.open(row['key'])as stream:
                    start=stream.readline()
                    if row['header'].startswith('ID,'):start=stream.readline()
                    # A workbook-exported week has no seconds and the order of equal stamps is unverified.
                    field=start.decode('utf-8-sig').split(',')[1]
                    if re.match(r'^\d+/\d+/\d+ \d+:\d+$',field):
                        while stream.read(16384):pass
                        print(row['label'],'omitted minute precision',flush=True)
                        continue
                    stream.seek(0)
                    a=unpack(row,stream,end)
                raw=dict(time=a.index.to_numpy(),values=a.to_numpy(dtype=float))
                if not f.exists():save_npz(f,**raw)
                else:
                    with np.load(f,allow_pickle=False)as d:
                        for k in raw:np.testing.assert_array_equal(raw[k],d[k])
                save(note,dict(spec=spec,sha=sha(f)))
            info=read(note)
            assert info['spec']==spec and info['sha']==sha(f)
            with np.load(f,allow_pickle=False)as d:a=pd.DataFrame(d['values'],columns=KEEP,index=d['time'])
            if i%12==0:print(utc(),row['label'],len(a),flush=True)
            if a is not None:frames.append(a)
    out=pd.concat(frames).sort_index(kind='stable')
    n=len(out)
    out=out.loc[~out.index.duplicated(keep=False)]
    assert out.index.max()+BUFFER<end
    counts={k:int(v) for k,v in out.notna().sum().items()}
    audit=inspect(out)
    for key,part in audit.items():print(key,[(k,r['n'],round(r['rho'],4),round(r['mean_abs_bp'],2))for k,r in part.items()])
    print('quotes',len(out),'duplicates',n-len(out),counts)
    return tic,out,audit,n-len(out),counts


def params():
    return dict(source=sha(NOTE),source_clock=sha(TAG),rules=sha(Path(__file__)),archive=sha(Path(value_screens.__file__)),
            delay=BUFFER,clock=OFFSET_LABEL,cut=CUTOFF,step=FAST,slack=ELAPSED,fields=list(KEEP),lags=list(LAGS),
            seed=SEED,seeds=list(SEEDS),data=sha(SETUP))


def check_clock(report):
    for k in ('0','1'):
        scores=report[k]
        assert scores['0']['n']>=3000 and scores['0']['rho']>.7
        assert all(r['rho']<.3 for label,r in scores.items() if label!='0')


def generate():
    f=ARCHIVE/'complete.json'
    if f.is_file():verified();return
    tic,a,audit,repeated,counts=pack()
    check_clock(audit)
    u=a.index.to_numpy(dtype=np.int64)
    values=dict(stamp=u,released=u+BUFFER,matrix=a.to_numpy(float))
    if not SAVED.exists():save_npz(SAVED,**values)
    else:
        with np.load(SAVED,allow_pickle=False)as d:
            for k,v in values.items():np.testing.assert_array_equal(d[k],v)
    publish(f,dict(spec=params(),file=sha(SAVED),duplicates=repeated,counts=counts,check=audit,
                   seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def verified():
    note=read(ARCHIVE/'complete.json')
    assert note['spec']==params()and note['file']==sha(SAVED)
    check_clock(note['check'])
    with np.load(SAVED,allow_pickle=False)as d:v=dict(d)
    assert np.all(v['stamp']+BUFFER==v['released'])and v['released'].max()<timeline().max()
    assert np.all(np.diff(v['stamp'])>0)
    return v


if __name__=='__main__':
    ArgumentParser().parse_args()
    generate()
