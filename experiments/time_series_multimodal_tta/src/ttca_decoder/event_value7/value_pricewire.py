"""A causal archive of reports and dated price news. No target or external outcome is exposed."""
from value_vintage import (SITE,REPORT,DAY,book,SERIES as MARKETS,defaultdict,date,ZONE,datetime,previous)
import value_vintage,value_recordpanel,value_crossbind
from value_crossbind import catalogue
from value_recordpanel import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,scope,calendar,panel,file)
from value_witnessmodel import aligned

BASE=WORK/'readings'
ARCHIVE=BANK/'readings'
START=BASE/'listed.json'
LABEL={'cpi':'consumer price index CPI','core_cpi':'core CPI excluding food and energy',
       'pce':'personal consumption expenditure PCE price','core_pce':'core PCE excluding food and energy'}
NEW='price'
LIMIT=35*DAY
FRESH=5*DAY
HEADLINES=('current month nowcast','daily revision to the current month estimate',
       'change since first estimate of the current month','prior month nowcast awaiting publication',
       'latest published monthly change','latest published change minus final preceding nowcast')
COLUMNS=('x','when','bill','row','other')
INDEX=('key','origin','name','field','kind')


def events(rows):
    out=defaultdict(list)
    for i,d in enumerate(rows,1):
        q=d|dict(index=i,ref=date.fromisoformat(d['period']))
        out[q['field']].append(q)
    for state in out.values():
        state.sort(key=lambda r:(r['time'],r['ref']))
    return out


def story(records,times):
    """Only infer that an estimate was final once the actual announcement is available."""
    series=iter(records);next_=next(series,None)
    estimates=defaultdict(list);released={};recent=None
    for i,cut in enumerate(times):
        while next_ and next_['time']<cut:
            q=next_;p=q['ref']
            if q['actual']:
                assert p not in released
                released[p]=q
                recent=q
            else:
                assert p not in released
                estimates[p].append(q)
            next_=next(series,None)
        ref=datetime.fromtimestamp(int(cut),ZONE).date().replace(day=1)
        today=estimates.get(ref,[])
        if today and cut-today[-1]['time']<=FRESH:
            yield i,0,today[-1],None
            if len(today)>=2:
                yield i,1,today[-1],today[-2]
                yield i,2,today[-1],today[0]
        old=previous(ref)
        if old not in released and estimates.get(old) and cut-estimates[old][-1]['time']<=FRESH:
            yield i,3,estimates[old][-1],None
        if recent and cut-recent['time']<=LIMIT:
            yield i,4,recent,None
            before=estimates.get(recent['ref'])
            if before:yield i,5,recent,before[-1]


def reports(times,feed):
    stamps=events(feed)
    for k in MARKETS:
        n,m=len(times),len(HEADLINES)
        a=np.full((n,m),np.nan);r=np.zeros_like(a,int);u=r.copy();available=r.copy()
        for i,j,d,b in story(stamps[k],times):
            assert d['time']<times[i]and not r[i,j]
            r[i,j]=d['index'];available[i,j]=d['time'];v=d['value']
            if b:
                assert b['time']<d['time']and b['ref']==d['ref']and not b['actual']
                u[i,j]=b['index'];v-=b['value']
            a[i,j]=v
        desc='Cleveland Fed US '+LABEL[k]+' inflation seasonally adjusted month-on-month percent'
        yield dict(key='price_'+k,origin=desc,name='published inflation estimates and announcements',
            field=HEADLINES,kind=NEW,x=a,row=r,other=u,when=available,bill=(r>0).astype(int)+(u>0))


def known(t):
    z=panel(calendar(t));n=len(z['time'])
    for tag in z['streams']:
        name,measures=catalogue(calendar(t),tag)
        if '.'in name:name=name.split('.')[0]
        take=[i for i,k in enumerate(measures)if str(k)not in ('age in days','last release gap in days')]
        for j in scope(t):
            a=z[tag+'_x'][:,j][:,take].astype(float)
            good=np.isfinite(a);rid=np.arange(1,n+1)
            # (calendar, record key, row) resolves back to the exact input row and its source id.
            yield dict(key=str(z[tag+'_keys'][j]),origin=str(z[tag+'_label'][j]),name=str(name),
                field=tuple(map(str,measures[take]))if isinstance(measures,np.ndarray)else tuple(measures[i]for i in take),
                kind=str(tag),x=a,row=rid[:,None]*good,other=np.zeros_like(a,int),
                when=z[tag+'_when'][:,j,None]*good,bill=z[tag+'_bill'][:,j,None]*good)


def stack(times,parts):
    data=list(parts)
    q={k:np.column_stack([v[k]for v in data])for k in COLUMNS}
    distinct=[v['key']for v in data]
    assert len(distinct)==len(set(distinct))
    q['time']=times
    for k in INDEX:q[k]=np.array([f if k=='field'else v[k] for v in data for f in v['field']])
    q['issuer']=np.repeat(np.arange(len(data)),[len(v['field'])for v in data])
    assert len(set(zip(q['key'],q['field'])))==q['x'].shape[1]
    valid=np.isfinite(q['x'])
    assert np.array_equal(q['row']>0,valid)and np.array_equal(q['bill']>0,valid)
    assert np.array_equal(q['when']>0,valid)and np.all(q['when']<q['time'][:,None])
    assert not np.any((q['other']>0)&~valid)
    assert not np.any(np.isinf(q['x']))and np.all(np.diff(times)>0)
    return q


def info():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
        limit=LIMIT,fresh=FRESH,notices=sha(REPORT),calendars={k:sha(file(k))for k in sorted(set(map(calendar,TASKS)))},
        parents=[sha(Path(m.__file__))for m in (value_recordpanel,value_crossbind,value_vintage)])


def filename(t):return ARCHIVE/(t+'.npz')


@lru_cache(1)
def build():
    f=START;cfg=info();tic=monotonic()
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        metadata={};rows=[]
        for t in TASKS:
            g=f.parent/(t+'.json');p=filename(t)
            if not g.exists():
                clock=panel(calendar(t))['time']
                a=stack(clock,[*known(t),*reports(clock,book())])
                summary=[]
                for k in sorted(set(a['kind'])):
                    u=a['kind']==k
                    x=a['x'][:,u]
                    summary.append(dict(task=t,kind=k,scheduled=len(x),fields=x.shape[1],
                        observed=int(np.isfinite(x).sum()),dates=int(np.isfinite(x).any(1).sum())))
                write_file(p,a)
                publish(g,dict(settings=cfg,task=t,sha=sha(p),rows=summary))
            h=read(g);assert h['settings']==cfg and h['sha']==sha(p)
            metadata[t]=sha(g);rows+=h['rows']
        publish(f,dict(settings=cfg,files=metadata,rows=table(f.with_suffix('.csv'),rows),
                       utc=utc(),seconds=monotonic()-tic))
    meta=read(f)
    assert meta['settings']==cfg and meta['rows']==sha(f.with_suffix('.csv'))
    return meta


@lru_cache(7)
def listings(t):
    meta=build();g=START.parent/(t+'.json');p=filename(t)
    assert meta['files'][t]==sha(g)and read(g)['sha']==sha(p)
    with np.load(p,allow_pickle=False)as a:return dict(a)


def indices(t,z):
    v=listings(t);i=aligned(t,z['ix'])
    assert (i>=0).all()
    np.testing.assert_array_equal(z['times'],v['time'][i])
    return i


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),build()['seconds'])
    print(START.with_suffix('.csv').read_text())
