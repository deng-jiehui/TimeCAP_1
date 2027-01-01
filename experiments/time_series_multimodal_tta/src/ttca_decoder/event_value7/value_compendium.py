"""Freeze the query vocabulary before exposure to the later fitted period or calibration labels."""
from value_bundles import (BASE,NOTE,frames,SCHEMAS,GUIDANCE,WEATHER,QUOTE,PUBLIC,run,plan,OUT,Path,TASKS,
        SPEC,SEED,SEEDS,read,sha,digest,utc,monotonic,publish,table,Counter,np,ArgumentParser,lru_cache,
        defaultdict,data,SETUP,signature)
from value_critique import REPORT,original,revised,observations,initial,MIN,EPS
from value_reconsider import repaired,compiled,WRITER,design
from value_formula import STAT
from value_widen import store
import value_bundles,value_formula,value_reconsider

INDEX=BASE/'dictionary.json'
GENERATORS=('original','revised','repaired','compiled')
METHODS=(*GENERATORS,'statistics','definitions')
# Expose semantic rules also to an automatic method, including the solution to the rain/snow problem.
PUBLIC_RULES={
    GUIDANCE:('mean(pop * (1 - fill(snow,0) - fill(ice,0)))','max(pop * (1 - fill(snow,0) - fill(ice,0)))',
             'mean(pop * fill(liquid,1))','mean(pop * (1 - fill(ice,0)) * (1 - fill(snow,0)))'),
    WEATHER:('mean(drops * (1 - frozen))','mean(traces * (1 - frozen))','change(pressure) - change(spread)'),
    QUOTE:('sum(move) / rms(vol)','last(move) / last(vol)','mean(move) / std(move)',
           'rms(move) / rms(vol)','last(move) - mean(move)','max(high) + min(low)'),
    PUBLIC:('last(reading) + change(reading) / 10','change(reading) / first(age)')}


def sources():
    return dict(zip(GENERATORS,(original(),revised(),repaired(),compiled()),strict=True))


def grammar(t,g):
    for method,index in sources().items():
        for name,v in index[t].get(g,{}).items():yield method,str(name),v
    for col in SCHEMAS[g]:
        for k in STAT:yield 'statistics',k+' '+col,k+'('+col+')'
    for i,expr in enumerate(PUBLIC_RULES[g]):yield 'definitions',str(i),expr


def decode(t):
    panels=observations()[t]['offered']
    groups={}
    for d in panels:groups.setdefault(d['key'][0],[]).append(tuple(d['key']))
    root={};trace=[]
    for g,keys in groups.items():
        key=keys[0]
        a=frames(t)[key]
        sample=initial(t)['ix']
        assert all(np.all(v['time'][sample]<data(t)['times'][sample])for v in [a])
        programs=defaultdict(list)
        for method,k,expression in grammar(t,g):
            txt,y=run(expression,{c:v[sample]for c,v in a['x'].items()},a['inside'][sample])
            outcome='ok'if y is not None else txt
            trace.append(dict(task=t,family=g,method=method,tag=k,output=expression,status=outcome))
            if y is not None and method not in programs[txt]:programs[txt].append(method)
        root[g]=dict(keys=[list(k)for k in keys],expressions=dict(programs))
    return root,trace


def spec():
    return dict(job=design(),answers=sha(WRITER),training=sha(REPORT),editions=sha(NOTE),source=sha(Path(__file__)),
        dependencies=[sha(Path(m.__file__))for m in (value_bundles,value_formula,value_reconsider)],
        seed=SEED,rules=digest(PUBLIC_RULES),variables=list(STAT),methods=list(METHODS),bound=MIN)


def available(t,g):
    out=defaultdict(set)
    for u in TASKS:
        if observations()[u]['end']>=observations()[t]['boundary']:continue
        if SPEC[u]['classes']!=SPEC[t]['classes']or g not in dictionary()[u]:continue
        for expr,origins in dictionary()[u][g]['expressions'].items():
            out[expr].update(origins if u==t else ['other_'+k for k in origins if k in GENERATORS])
    return sorted((k,sorted(v))for k,v in out.items())


@lru_cache(1)
def dictionary():
    a=read(INDEX)
    cfg=spec()
    # The earlier builder already froze the same dictionary. It stopped at a zero time on a support row.
    old=dict(cfg,source='775c468d1913c0637e223cc3ef73b273c7bef6910162a12a3c7012aebdc5a6f8')
    assert a['config']in (cfg,old)and a['digest']==digest(a['tasks'])
    return a['tasks']


def record():
    if INDEX.exists():
        dictionary()
        return
    tic=monotonic()
    assert not (OUT/'frozen.json').exists()
    desc={};traces=[]
    for t in TASKS:
        desc[t],records=decode(t)
        traces+=records
    count=Counter((m['method'],m['status'])for m in traces)
    print(utc(),count)
    publish(INDEX,dict(config=spec(),tasks=desc,digest=digest(desc),trace=table(INDEX.with_suffix('.csv'),traces),
        counts={k:dict((s,n)for (method,s),n in count.items()if method==k)for k in METHODS},
        elapsed=monotonic()-tic,utc=utc()))


def instrument(t):return BASE/'measure'/(t+'.json')


def audit_times(z,stamps,issuers):
    assert stamps.shape==issuers.shape and np.all(stamps>=0)
    has=issuers!=''
    np.testing.assert_array_equal(stamps>0,has)
    assert (z['source'][z['times']==0]=='support').all()
    assert ((stamps<z['times'][None,:])|~has).all()


def seal(t):
    meta=instrument(t)
    p=meta.with_suffix('.npz')
    if meta.exists():
        assert read(meta)['input']==sha(INDEX)and read(meta)['output']==sha(p)
        return
    tic=monotonic()
    assert not (OUT/'frozen.json').exists()
    keys=[];rows=[];terms=[];codes=[];issuers=[];stamps=[]
    for g,d in dictionary()[t].items():
        choices=available(t,g)
        for key in d['keys']:
            a=frames(t)[tuple(key)]
            i=len(keys)
            keys.append(key);issuers.append(a['keys']);stamps.append(a['time'])
            for expr,tags in choices:
                v,x=run(expr,a['x'],a['inside'])
                assert v==expr and x is not None
                assert np.isnan(x[a['keys']=='']).all()
                terms.append(dict(key=i,text=expr,types=tags))
                rows.append(x);codes.append(i)
    z=data(t)
    audit_times(z,np.array(stamps),np.array(issuers))
    output=store(p,dict(ids=z['ids'],receipts=np.column_stack(issuers),published=np.column_stack(stamps),
                   values=np.column_stack(rows),source=np.array(codes)))
    cfg=dict(input=sha(INDEX),compiler=sha(Path(__file__)),terms=terms,sources=keys,output=output,seconds=monotonic()-tic,utc=utc())
    publish(meta,cfg)
    print(utc(),t,len(keys),len(terms),round(cfg['seconds'],1))


@lru_cache(7)
def material(t):
    f=instrument(t);m=read(f)
    p=f.with_suffix('.npz')
    assert m['input']==sha(INDEX) and sha(p)==m['output']
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_array_equal(d['ids'],data(t)['ids'])
    audit_times(data(t),d['published'].T,d['receipts'].T)
    assert len(m['terms'])==d['values'].shape[1]
    return dict(terms=m['terms'],keys=m['sources'],**d)


if __name__=='__main__':
    ArgumentParser().parse_args()
    record()
    for t in TASKS:seal(t)
