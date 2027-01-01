"""Restore components of already settled training labels. No sub-event can enter the live archive."""
from value_bottleneck import (TASKS,SEEDS,SEED,OUT,SETUP,Path,sha,digest,read,publish,table,utc,monotonic,
           lru_cache,defaultdict,Counter,np,ArgumentParser,STUDY,DAY,data,limit,history,labels,SPEC,
           training,settle,controls,normal,center,MARK,SIGN,reports,save_npz,REPRESENT)
from value_data import limits,input_path,prefix
from value_sequences import GUIDANCE,WEATHER,QUOTE,PUBLIC
from value_askwhen import relation
from value_teacherlog import FIELDS,SURFACE,TAPE,WEEKLY
from datetime import timedelta
import pandas as pd
import weather_holdout as source
import warnings,value_teacherlog,value_arrival

AREA=STUDY.parent/'components'
STAGES=('fit','cal','review')
CONTRACT={'hourly':('An event is at least one hour whose description contains rain, excluding the '
                     'exact description light rain. Snow alone does not count.'),
          'single':'The target is a single settled value classified by the stated boundaries.'}


def frequency(t):return 'hourly' if GUIDANCE in {x[0]for x in labels(t)}else 'single'


def descriptions(city,start,stop):
    assert stop>start
    raw=source._hours('weather_description',[city],start,stop)[city].str.strip().str.lower()
    assert raw.notna().all()
    return raw.to_numpy().reshape(-1,24)


def parse(raw):
    arr=np.asarray(raw,str)
    light=arr=='light rain';wet=np.char.find(arr,'rain')>=0
    frozen=(np.char.find(arr,'snow')>=0)|(np.char.find(arr,'freez')>=0)
    actual=wet&~light
    return dict(positive=actual,light=light,frozen=frozen,wet=wet)


@lru_cache(21)
def resolve(t,s):
    cut=limit(t,s)
    u=data(t);n=int(np.sum(u['end']<cut))
    assert 0<n<limits(t)[1] and np.all(u['end'][:n]<cut) and np.all(u['end'][n:]>=cut)
    y=prefix(input_path(t),'train_y',n).astype(int).ravel()
    k=len(SPEC[t]['classes'])
    extra={}
    if frequency(t)=='hourly':
        assert sha(source.ZIP)==source.ZIP_SHA
        start=pd.Timestamp(int(u['start'][0]),unit='s')
        stop=pd.Timestamp(int(u['end'][n-1]),unit='s')
        assert np.all(u['end'][:n]-u['start'][:n]==DAY)
        assert np.all(np.diff(u['start'][:n])==DAY)
        assert k==2 and stop<pd.Timestamp(cut,unit='s')
        city=source.ORIGINAL[t.split('_')[-1]]
        extra=parse(descriptions(city,start,stop))
        log=extra['positive'].astype(int)
        assert np.array_equal(log.max(1),y)
    else:log=y[:,None]
    assert np.array_equal(np.eye(k)[y].shape,(n,k))and np.min(log)>=0 and np.max(log)<k
    return dict(ids=u['ids'][:n],ends=u['end'][:n],last=int(max(u['end'][:n])),limit=cut,
                target=y,components=log,**extra)


def select(t,s,ix):
    d=resolve(t,s)
    ix=np.asarray(ix,int)
    assert min(ix)>=0 and max(ix)<len(d['ids'])
    assert max(d['ends'][ix])<limit(t,s)
    np.testing.assert_array_equal(d['ids'][ix],data(t)['ids'][ix])
    return d['components'][ix]


def metadata():
    return dict(code=sha(Path(__file__)),source=sha(Path(source.__file__)),raw=sha(source.ZIP),
            reports=sha(MARK),observations=sha(SIGN),seed=SEED,definition=CONTRACT,
            parent=[sha(Path(m.__file__))for m in (value_teacherlog,value_arrival)])


def audit(t):
    # Early association diagnostics only. No selection by the diagnostic correlations.
    h,z=history(t,'fit');d=resolve(t,'fit')
    ix=h['ix'];k=len(SPEC[t]['classes'])
    labels_=select(t,'fit',ix)
    obs=np.eye(k)[labels_];actual=np.eye(k)[h['y']]
    np.testing.assert_array_equal(h['y'],d['target'][ix])
    record=dict(task=t,n=len(ix),components=int(labels_.size),first=int(d['limit']),end=d['last'],
       wet=0,excluded_light=0,frozen=0,digest=digest(h['ids'].tolist()))
    if 'light' in d:
        rain=labels_.any(1)
        for key,cond in [('wet',d['wet'][ix]),('excluded_light',d['light'][ix]&~rain[:,None]),
                         ('frozen',d['frozen'][ix]&~rain[:,None])]:record[key]=int(cond.any(1).sum())
    rows=[]
    def log(a,item,release,source):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            day=np.nanmean(a,axis=1)
        for c in range(k):
            rc=relation(day,actual[:,c])
            re=relation(day,actual[:,c]-h['p'][:,c])
            q=dict(task=t,focus=c,side=release,source=source,term=item,by_day=rc,vs_error=re)
            if a.shape[1]==obs.shape[1]and a.shape[1]>1:
                q['equal']=relation(a.ravel(),obs[:,:,c].ravel())
                for r in (-6,-3,-1,1,3,6):
                    u,v=(a[:,:r],obs[:,-r:,c])if r<0 else (a[:,r:],obs[:,:-r,c])
                    q[str(r)]=relation(u.ravel(),v.ravel())
                light=d['light'][ix] if 'light' in d else np.zeros_like(labels_,bool)
                valid=light|(labels_>0)
                q['contrast']=relation(a[valid],obs[:,:,c][valid])
            else:
                for v in ['equal','contrast','-6','-3','-1','1','3','6']:q[v]=0.
            rows.append(q)
    for (kind,key,doc),x,times in settle(t,ix,d['limit']):
        for j,term in enumerate(FIELDS[kind]):log(x[:,:,j],term,'after',key)
    for item in labels(t):
        doc=reports(t,'from_now')[item]
        assert np.all(doc['time'][ix]<h['times'])
        for name,v in doc['x'].items():log(v[ix],name,'before',item[1])
    return record,rows


def run():
    dest=AREA/'fit.json'
    cfg=metadata()
    if dest.is_file():
        d=read(dest)
        assert d['spec']==cfg and d['profile']==sha(dest.with_suffix('.csv'))
        return
    start=monotonic()
    assert not (OUT/'frozen.json').exists()
    summary=[];rows=[]
    for t in TASKS:
        rec,items=audit(t)
        summary.append(rec);rows+=items
        print(utc(),t,rec['components'],rec['excluded_light'],rec['frozen'],round(monotonic()-start,2))
    publish(dest,dict(spec=cfg,summary=summary,profile=table(dest.with_suffix('.csv'),rows),
                   seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
