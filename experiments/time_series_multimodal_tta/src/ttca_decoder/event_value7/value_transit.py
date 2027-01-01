"""Common, as-of, queryable event measurements. The live API never yields an unrequested value."""
from value_aftershock import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,MINUTE,MAX_STALE,PAUSE,MARKET,MARKETS,
      REGULAR,OFFSET,H,RESOLUTION,LAG,timeline,aligned,quote,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,GUIDANCE,WEATHER,PUBLIC,SPC,
      VX,QUOTE,sheets,prior,eligible,moved,reach,BOUND,absent,strict,freeze,review_calibration,pick,result,
      snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,
      STAGES,DEPLOY,brief,record,document,episodes,BOARD,SEC,NOTE as QUERIES,marker,dispatches)
from value_cellmotion import NOTE as RADAR,scans
import value_cellmotion,value_momentary,value_aftershock,value_tickbook

HOME=ROOT/'inventory'
DONE=HOME/'complete.json'
COLUMNS=('x','time','receipt','source')


def library(t):
    yield from episodes(t)
    yield from dispatches(t)
    yield from scans(t)


def expand(t):
    tic=monotonic();u=data(t)
    h,z=history(t,'fit')
    basis=h['ix']
    assert u['end'][basis].max()<min(z['times'])
    repeated=fixed(t)
    fields=[];matrix=dict(ids=u['ids'],clock=u['times'])
    for row in library(t):
        j=len(fields)
        ok=(row['time']>0)&(u['source']!='support')
        # Global issue adapters may omit empty histories. The deployed dictionary only uses earlier support.
        if ok[basis].sum()<MIN:continue
        assert np.all(row['time'][ok]<u['times'][ok])
        assert np.all(np.isfinite(row['x'][ok]).any(1))
        touches=row['routine']in repeated
        meta={k:r for k,r in row.items()if k not in ('x','time','extra')}
        if row['extra']is not None:source=row['extra']['source']
        else:source=np.array(['']*len(ok))
        references=['']*len(ok)
        for i in np.flatnonzero(ok):
            doc=document(row,i)
            references[i]=digest((doc['content'],doc['ts'],row['origin'],str(source[i]),int(u['times'][i])))
        matrix[str(j)+'_x']=np.where(ok[:,None],row['x'],np.nan)
        matrix[str(j)+'_time']=np.where(ok,row['time'],0)
        matrix[str(j)+'_receipt']=np.array(references)
        matrix[str(j)+'_source']=np.where(ok,source,'')
        fields.append(dict(**meta,related=touches,support=int(ok[basis].sum()),width=len(row['keys'])))
    assert len({(r['code'],r['title'],r['axis'],r['origin'])for r in fields})==len(fields)
    return fields,matrix,dict(earliest=digest(h['ids'].tolist()),last=int(h['end'].max()),
          issued=int(z['times'].min()),delay=monotonic()-tic)


def config():
    return dict(code=sha(Path(__file__)),input=sha(SETUP),catalogue=sha(prior),forecast=sha(RADAR),
        market={code:sha(quote(code))for code in MARKET},source=sha(BOARD),book=sha(marker('board')),
        vocabulary=sha(QUERIES),filings=sha(SEC),minimum=MIN,seeds=list(SEEDS),seed=SEED,
        parents=[sha(Path(m.__file__))for m in (value_cellmotion,value_momentary,value_aftershock,value_tickbook)])


def build():
    start=monotonic();params=config()
    if DONE.is_file():
        for t in TASKS:load(t)
        return
    assert not (OUT/'frozen.json').is_file()
    files={};rows=[]
    for t in TASKS:
        q=HOME/(t+'.json');p=q.with_suffix('.npz')
        if not q.exists():
            fields,matrix,info=expand(t)
            if not p.exists():save_npz(p,**matrix)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in matrix.items():np.testing.assert_array_equal(src[k],v)
            publish(q,dict(cfg=params,fields=fields,file=sha(p),info=info,utc=utc()))
        m=read(q)
        assert m['cfg']==params and sha(p)==m['file']
        files[t]=sha(q)
        rows.extend(dict(task=t,j=j,**{k:r[k]for k in ('group','code','title','axis','cost','origin',
             'related','support','width')})for j,r in enumerate(m['fields']))
        print(utc(),t,len(m['fields']),round(monotonic()-start,2))
    publish(DONE,dict(cfg=params,files=files,table=table(DONE.with_suffix('.csv'),rows),
         seconds=monotonic()-start,utc=utc()))


@lru_cache(7)
def load(t):
    meta=read(DONE);q=HOME/(t+'.json');p=q.with_suffix('.npz');r=read(q)
    assert meta['cfg']==r['cfg']==config()and sha(q)==meta['files'][t]and sha(p)==r['file']
    assert r['info']['last']<r['info']['issued']==limit(t,'fit')
    rows=[]
    with np.load(p,allow_pickle=False)as d:
        u=data(t)
        for k,name in [('clock','times'),('ids','ids')]:np.testing.assert_array_equal(d[k],u[name])
        for j,row in enumerate(r['fields']):
            x={k:d[str(j)+'_'+k]for k in COLUMNS}
            ok=x['time']>0
            assert np.all(x['time'][ok]<u['times'][ok])and not np.any(np.isfinite(x['x'][~ok]))
            assert np.array_equal(ok,x['receipt']!='')
            rows.append(row|x)
    return rows


def query(t,i,j):
    if j<0:return None
    row=load(t)[j];u=data(t)
    doc=document(row,i)
    if not doc:return None
    assert doc['ts']<u['times'][i]
    ref=digest((doc['content'],doc['ts'],row['origin'],str(row['source'][i]),int(u['times'][i])))
    assert ref==row['receipt'][i]
    return dict(**doc,id=ref,cost=row['cost'],origin=row['origin'],issuer=str(row['source'][i]))


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()
