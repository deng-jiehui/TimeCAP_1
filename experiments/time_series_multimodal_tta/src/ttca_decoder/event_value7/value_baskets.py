"""Ask one time-bounded question about a published instrument, its own baseline, or market breadth."""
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
from value_snaptime import (verified,KEEP,ARCHIVE,ELAPSED,BUFFER,FAST)
from value_barview import TICKERS,MENU,DEST as PUBLISHED
import value_snaptime

SCENE=AREA/'book'
NOTEBOOK=SCENE/'complete.json'
FABRIC=LOCAL/'book.json'
SCREENS='market snapshot'
CLOSE_DELAY=12*MINUTE
NOBS=60
WARM=15
SUBSETS={'equity futures':('ES','NQ','RTY'),'stock funds':('SPY','QQQ','IWM'),
         'sector funds':('XLK','XLF','XLP','XLY','XTN'),
         'large technology shares':('AAPL','MSFT','NVDA'),
         'credit versus long bonds':('HYG','TLT')}
EXTRA=('ES','NQ','RTY','SPY','QQQ','IWM','TLT','HYG')
CATEGORIES={**SUBSETS,**{x:(x,)for x in EXTRA}}
SPACE={k:tuple(KEEP.index(v)for v in s)for k,s in CATEGORIES.items()}
CHANGE='price change percent'
PCTL='signed magnitude percentile'
SCALE=100.
TINY=1.e-10


def segment(values,trade,lo,hi):
    if hi<=lo or lo%FAST or hi%FAST:return
    points=np.arange(lo,hi+FAST,FAST)
    i=np.searchsorted(values['stamp'],points,side='right')-1
    if i.min()<0 or not (points-values['stamp'][i]<=ELAPSED).all():return
    assert (values['stamp'][i]<=points).all()
    if values['released'][i[-1]]>=trade:return
    assert len(np.unique(i))==len(i)
    return i


def relative_path(path):
    p=np.log(path/path[0])*SCALE
    delta=np.diff(p,axis=0)
    avg=p.mean(1);r=avg[-1]
    out={CHANGE:r,'absolute price change':abs(r),'realized variation':np.linalg.norm(np.diff(avg)),
         'high minus low':avg.max()-avg.min(),'high minus close':avg.max()-r,
         'close minus low':r-avg.min(),'largest one minute move':np.max(np.abs(delta))}
    if p.shape[1]>1:
        out.update({'positive breadth':np.mean(p[-1]>0.),'average absolute price change':np.abs(p[-1]).mean(),
            'return dispersion':p[-1].std(),'first minus last':p[-1,0]-p[-1,-1],
            'majority excess':abs(np.sign(p[-1]).mean()),
            'disagreement variation':np.linalg.norm(delta.std(1))})
    return out


def tools(cut,span,values):
    end=cut-CLOSE_DELAY
    start=open_(cut//DAY)
    lo=end-span*FAST if span>0 else start+FAST
    if end>start+390*FAST or lo<start or lo>=end:return
    ids=segment(values,cut,lo,end)
    if ids is None:return
    panel=values['matrix'][ids]
    at=int(values['released'][ids[-1]])
    axis=str(span)+' minutes'if span>0 else 'session since first minute'
    for label,columns in SPACE.items():
        x=panel[:,columns]
        if not (np.isfinite(x)&(x>0.)).all():continue
        # Stale closing quotes cannot stand in for a measured flat market.
        if np.any(np.ptp(x,axis=0)==0.):continue
        measures=relative_path(x)
        fields=list(CATEGORIES[label])
        if label+'_volume' in KEEP:
            volume=panel[:,KEEP.index(label+'_volume')]
            if np.isfinite(volume).all()and (np.diff(volume)>=0.).all()and volume[-1]>volume[0]:
                measures['cumulative volume change']=volume[-1]-volume[0]
                measures['average volume per minute']=(volume[-1]-volume[0])/(len(volume)-1.)
                fields.append(label+'_volume')
        receipt=digest([label,fields,lo,end,ids.tolist()])
        yield label+'/'+str(span),dict(issuer=label,axis=axis,cut=cut,at=at,lo=lo,hi=end,
                fields=fields,views=[int(ids[0]),int(ids[-1])],channel=SCREENS,values={k:float(v)for k,v in measures.items()},
                receipt=receipt,cost=int(len(ids)*len(fields)),proxy=True,repeated=False)


def ranked(v,x):
    assert len(x)>=WARM
    return float(np.sign(v)*((np.abs(x)<abs(v)).sum()+.5*(np.abs(x)==abs(v)).sum())/len(x))


def expand(row,history):
    # No access to concurrent releases or unmatched jurisdictions in a percentile.
    current=row['values'];hist=history[-NOBS:]
    if not hist:return
    assert hist[-1]['cut']<row['cut']and hist[-1]['at']<row['cut']
    x=np.array([r['values'][CHANGE]for r in hist])
    if len(x)<WARM:return
    v=current[CHANGE]
    current[PCTL]=ranked(v,x)
    current['change versus earlier scale']=float(v/(np.sqrt(np.mean(x*x))+TINY))
    if 'cumulative volume change'in current:
        recent=[h['values']['cumulative volume change']for h in hist[-DAYS:]if 'cumulative volume change'in h['values']]
        if len(recent)>=WARM:current['volume relative to recent average']=float(np.log(current['cumulative volume change']/np.mean(recent)))
    row['prior']=dict(count=len(x),last_cut=int(hist[-1]['cut']),start_cut=int(hist[0]['cut']),
                      hash=digest([r['receipt']for r in hist]))


def cfg():
    return dict(files=[sha(Path(x.__file__))for x in (value_barview,value_snaptime)],
        sources=[sha(ARCHIVE/'complete.json'),sha(PUBLISHED/'complete.json')],menu=list(MENU),close=CLOSE_DELAY,
        code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),width=NOBS,minimum=WARM,days=DAYS,cut=sha(SETUP))


def build():
    if NOTEBOOK.exists():catalog();return
    tic=monotonic();result={};older=defaultdict(list)
    d=verified();original=volumes()
    coverage=Counter();partial=Counter()
    for cut in timeline().tolist():
        rows={}
        for label,r in original.get(str(cut),{}).items():
            rows[label]=dict(r,values=dict(r['values']))
        for span in MENU:
            for k,v in tools(cut,span,d):
                assert k not in rows
                rows[k]=v
        for k,r in rows.items():
            assert r['cut']==cut and r['at']<cut and CHANGE in r['values']
            expand(r,older[k])
            assert all(np.isfinite(v)for v in r['values'].values())
            coverage[k]+=1
            if PCTL in r['values']:partial[k]+=1
            older[k].append(r)
        if rows:result[str(cut)]=rows
    save(FABRIC,result)
    publish(NOTEBOOK,dict(spec=cfg(),file=sha(FABRIC),sources=dict(coverage),ranks=dict(partial),
                  seconds=monotonic()-tic,utc=utc()))
    for k in ['ES/30','sector funds/30','credit versus long bonds/30','JPXJPY/30','SPXUSD/30']:
        print(k,coverage[k],partial[k])
    print('facts',sum(len(r['values'])for a in result.values()for r in a.values()),'cutoffs',len(result))


@lru_cache(1)
def catalog():
    f=read(NOTEBOOK)
    assert f['spec']==cfg()and sha(FABRIC)==f['file']
    return read(FABRIC)


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()
