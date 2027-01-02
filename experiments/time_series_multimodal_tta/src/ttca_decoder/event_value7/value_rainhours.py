"""Keep the intensity of ordinary and special observation reports, including earlier entries in the same hour."""
from value_weathercodes import (REGISTRY,GROUPS,REGIONS,streams,WAIT,HOUR,date_clock,target,state,WET,
      observation,DONE)
from value_positionfiles import (OUT,CACHE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,utc,monotonic,
       np,lru_cache,ArgumentParser,DAY,Counter,defaultdict,save_npz,ROOM,REPO,re)
from value_replymatch import write_file
import value_weathercodes,value_specials

CENTRE=ROOM/'reports'
ROOT=REPO/'intensity'
LEDGER=CENTRE/'complete.json'
WINDOWS=(1,3,6,12,24)
LAGS=(0,1)
TERMS=('moderate or heavy rain','light rain','heavy rain','mixed or freezing rain',
       'drizzle','rain with thunder','rain showers')
COLUMNS=tuple(f'{h}h bins with {v}'for h in WINDOWS for v in TERMS)
MANUAL='https://www.weather.gov/media/zse/metar_decode_key.pdf'
AGENCY='https://mesonet.agron.iastate.edu/request/download.phtml'


def codes(text):
    # Use only present weather in the body, never station remarks or vicinity. A mixed group
    # has one combined intensity. Do not infer the rain component's individual intensity.
    v=text.partition(' RMK')[0].split()
    tokens=[w for w in v if WET.fullmatch(w)]
    rain=[w for w in tokens if 'RA'in w]
    pure=[w for w in rain if re.fullmatch(r'[+-]?(?:SH|TS)?RA(?:BR|FG)?',w)]
    return (any(not w.startswith('-')for w in pure),any(w.startswith('-')for w in pure),
           any(w.startswith('+')for w in pure),len(pure)<len(rain),
           any('DZ'in w for w in tokens),any('TS'in w for w in pure),any('SH'in w for w in pure))


def clean(code,rows):
    entries=defaultdict(list)
    for number,when,body in rows:entries[when].append((number,body))
    counts=Counter();accepted=[]
    for when,g in entries.items():
        if len(g)!=1:counts['ambiguous']+=len(g);continue
        line,body=g[0]
        why=state(code,when,body)
        counts[why]+=1
        if why=='original':accepted.append((date_clock(when),line,codes(body)))
    accepted.sort()
    assert sum(counts.values())==len(rows)
    return accepted,dict(counts)


def index(clock,entries):
    # Source-row IDs refer to the exact decompressed archive record, before the position filter.
    stamps=np.array([v[0]for v in entries],int)
    assert np.all(np.diff(stamps)>0)
    rows=np.array([v[1]for v in entries],int)
    tags=np.array([v[2]for v in entries],int).reshape(-1,len(TERMS))
    depth=max(WINDOWS)+max(LAGS)
    right=clock[:,None]-WAIT-HOUR*np.arange(depth)
    stop=np.searchsorted(stamps,right,side='left')
    start=np.searchsorted(stamps,right-HOUR,side='left')
    old=np.concatenate((np.zeros((1,len(TERMS)),int),np.cumsum(tags,axis=0)),axis=0)
    flags=old[stop]-old[start]>0
    hit=stop>start
    assert not flags[~hit].any()
    idx=stop-1
    last=np.zeros_like(idx);ids=np.full_like(idx,-1)
    last[hit]=stamps[idx[hit]];ids[hit]=rows[idx[hit]]
    assert (last[hit]<right[hit]).all()and (last[hit]>=right[hit]-HOUR).all()
    return dict(times=clock,rows=rows,stamp=stamps,tags=tags.astype(bool),start=start,stop=stop,flags=flags,
                last=last,latest=ids)


def summary(d,lag):
    assert lag in LAGS
    values=[]
    for h in WINDOWS:
        col=slice(lag,lag+h)
        ok=(d['stop'][:,col]>d['start'][:,col]).all(1)
        count=d['flags'][:,col].sum(1)
        assert not np.any(count>h)
        values.append(np.where(ok[:,None],count,np.nan))
    x=np.concatenate(values,axis=1)
    usable=np.isfinite(x).any(1)
    at=np.where(usable,d['last'][:,lag]+WAIT+lag*HOUR,0)
    assert np.all(at[usable]<d['times'][usable])
    return x,at


def file(code):return ROOT/(code+'.npz')
def stamp(code):return CENTRE/(code+'.json')


def config():
    return dict(script=sha(Path(__file__)),inventory=sha(REGISTRY),observed=sha(DONE),
         manual=MANUAL,source=AGENCY,fields=list(TERMS),limit=WAIT,windows=list(WINDOWS),
         lags=list(LAGS),seed=SEED,seeds=list(SEEDS),components=[sha(Path(m.__file__))for m in
         (value_weathercodes,value_specials)])


def extract(code,rows,batch,source,cfg):
    dest=file(code);meta=stamp(code)
    d=observation(code)
    entries,c=clean(code,rows)
    out=index(d['clock'],entries)
    # The previous station reader retained only the last report in each of 13 one-hour bins.
    end=d['row'].shape[1]
    np.testing.assert_array_equal(out['latest'][:,:end],d['row'])
    np.testing.assert_array_equal(out['last'][:,:end],d['stamp'])
    np.testing.assert_array_equal((out['stop']-out['start'])[:,:end],d['count'])
    if dest.exists():
        with np.load(dest,allow_pickle=False)as src:
            for k,v in out.items():np.testing.assert_array_equal(v,src[k])
    else:write_file(dest,out)
    summary_rows=[]
    for h in LAGS:
        x,at=summary(out,h)
        v=out['flags'][:,h:h+24,0]
        windows=(out['stop'][:,h:h+24]-out['start'][:,h:h+24])
        f=np.isfinite(x[:,-len(TERMS)])
        pos=out['stop'][:,h:h+24]-1
        old=out['tags'][pos[f],0]if f.any()else np.empty((0,24))
        summary_rows.append(dict(station='K'+code,lag=h,n=len(at),available=int(f.sum()),
           multi=int((windows[f]>1).any(1).sum()),wet=int(v[f].any(1).sum()),
           recovered=int((v[f].any(1)&~old.astype(bool).any(1)).sum())))
    publish(meta,dict(spec=digest(cfg),code=code,source=source,batch=batch,rows=len(rows),counts=c,
              data=sha(dest),summary=summary_rows))


def run():
    if LEDGER.exists():check();return
    tic=monotonic();cfg=config();r=read(REGISTRY)
    files={};stats=[];counts=Counter()
    for batch,(group,stream)in enumerate(streams()):
        pending={k:[]for k in group if not stamp(k).exists()}
        if pending:
            for j,(site,at,text)in enumerate(stream):
                if site in pending:pending[site].append((j,at,text))
        for c in group:
            q=stamp(c);src=r['files'][batch]['file']
            if not q.exists():extract(c,pending[c],batch,src,cfg)
            d=read(q)
            assert d['spec']==digest(cfg)and d['rows']==r['reports'][c]and d['source']==src
            assert d['data']==sha(file(c))and d['batch']==batch
            counts.update(d['counts']);files[c]=sha(q);stats+=d['summary']
        print(utc(),batch,len(files),counts['original'],round(monotonic()-tic,1),flush=True)
    assert sum(counts.values())==r['total']
    publish(LEDGER,dict(spec=cfg,files=files,counts=dict(counts),summary=table(LEDGER.with_suffix('.csv'),stats),
             utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def check():
    d=read(LEDGER)
    assert d['spec']==config()and d['summary']==sha(LEDGER.with_suffix('.csv'))
    return d


@lru_cache(52)
def load(code):
    assert check()['files'][code]==sha(stamp(code))and read(stamp(code))['data']==sha(file(code))
    with np.load(file(code),allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
