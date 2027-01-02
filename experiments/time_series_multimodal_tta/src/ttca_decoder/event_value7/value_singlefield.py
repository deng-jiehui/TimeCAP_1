"""A single observed fact per request. Statistical pilots have identical or larger freedom of choice.
Orderable controls depend only on the planning history, never the current response or later target.
"""
from value_singlewriter import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,
    PAPER,CLOCKS,ZONE,KEEP,fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,HOME,PREVIOUS,POLICIES,STANDARD,items,EXTEND,
    batches,subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE,TOL,ENOUGH,accepted,
    combinations,normal,control,orientation,split_times,evidence,linked,VIEW,PLAN,AREA,SUMMARY,
    pairs,components,held,STOCK,IDEA,QUERIES,EFFORT,HIDE,HIDDEN,COLD,MIXED,FLIP,VOID,OLD,LABEL,
    BARE,FREE,AGENDA,answers,shortlist)
from value_counterread import missing
from value_counterretain import direction,PAIRWISE,TOP
from value_counterboard import key
import value_singlewriter,value_singlelesson,value_counterretain,value_counterread

STORE=KEEP/'unit'/'new'
EXTRA=AREA/'new'
BOARD=AREA/'costs'
PRICES=BOARD/'book.json'
LEDGER=BOARD/'earned.json'
PILOT='automatic'
STABLE='consistency'
WIDE='exhaustive'
CHOICE='open_only'
OBJECT='subject_only'
REVERSE='estimate_direction'
WORD='same_word'
NEAR='same_topic'
PASSED='same_plan'
RANK='same_service'
COVER='same_examples'
SKIP='no_example'
FIRST='same_parent'
CROSS=(WORD,NEAR,PASSED,RANK,COVER,SKIP,FIRST)
POOL=(*AGENDA,PILOT,STABLE,WIDE,CHOICE,OBJECT,REVERSE)


def extra_file(t,lag):return STORE/str(lag)/(t+'.npz')


@lru_cache(2)
def acquire(lag):
    assert lag in CLOCKS
    tic=monotonic()
    f=EXTRA/str(lag)/'complete.json'
    cfg=dict(code=sha(Path(__file__)),plan=sha(QUERIES),layer=sha(EXTEND/str(lag)/'complete.json'),
          seed=SEED,lag=lag,tool=sha(Path(value_counterread.__file__)))
    if not f.exists():
        files={}
        for t in TASKS:
            if t not in eligible():continue
            names,_=items(t,lag)
            wanted={r['word']for r in answers()if r['t']==t and r['kind']==PAPER and r['word']}
            add=sorted(wanted-{w for k,w in names if k==PAPER})
            if not add:continue
            p=f.parent/(t+'.json')
            if not p.exists():
                values,n=missing(t,lag,add)
                write_file(extra_file(t,lag),dict(x=values))
                publish(p,dict(cfg=cfg,add=add,n=n,file=sha(extra_file(t,lag))))
            u=read(p)
            assert u['cfg']==cfg and u['add']==add and u['file']==sha(extra_file(t,lag))
            files[t]=sha(p)
            print(utc(),t,lag,len(add),u['n'],flush=True)
        publish(f,dict(cfg=cfg,files=files,seconds=monotonic()-tic,utc=utc()))
    a=read(f);assert a['cfg']==cfg
    return a


@lru_cache(14)
def measures(t,lag=0):
    names,x=items(t,lag)
    u=acquire(lag)
    if t in u['files']:
        f=EXTRA/str(lag)/(t+'.json');a=extra_file(t,lag)
        assert u['files'][t]==sha(f)and read(f)['file']==sha(a)
        with np.load(a,allow_pickle=False)as d:y=d['x']
        j=next(j for j,(k,w)in enumerate(names)if k==PAPER)
        np.testing.assert_array_equal(np.isfinite(y),np.broadcast_to(np.isfinite(x[:,j:j+1]),y.shape))
        x=np.column_stack([x,y])
        names=names+[(PAPER,w)for w in read(f)['add']]
    assert len(set(names))==len(names)==x.shape[1]
    if lag:assert measures(t)[0]==names
    return names,x


def precedence(t):
    names,x=measures(t)
    z=combine(t)
    use=z['phase']==0
    p=z['p'].mean(0);s=x[z['ix'][use]]
    d=components(p[use],z['y'][use],s,p[:0],s[:0])
    end=int(z['end'][use].max())
    assert end<min(prior(t,TRAIN)['times'])
    return names,d['beta'],end


def arrange(t):
    names,raw,end=precedence(t)
    number=len(fields(t)[0])
    terms={u:i for i,u in enumerate(names)}
    limits=pairs(len(SPEC[t]['classes']))
    options={k:[]for k in POOL}
    groups=sorted({k for k,w in names})
    pol={};top={};stable={}
    pool={}
    def enter(k,a,b,j,s):
        assert names[j][0]==k
        return pool.setdefault(key(k,a,b,[(j,s)]),len(pool))
    for col,(a,b)in enumerate(limits):
        d=np.where(raw[:,col]<0,-1,1)
        pol[a,b]=d
        pol[b,a]=-d
        for k in groups:
            ordered,rank,sign=shortlist(t,k,a,b)
            assert set(ordered)==set(rank)=={i for i in range(number)if names[i][0]==k}
            chosen=[enter(k,a,b,j,d[j])for j in ordered]
            top[k,a,b]=chosen[0]
            stable[k,a,b]=enter(k,a,b,rank[0],sign[rank[0]])
            options[PILOT].append(chosen[0])
            options[STABLE].append(stable[k,a,b])
            options[WIDE]+=chosen
    def register(r):
        k,a,b=(r[j]for j in ('kind','a','b'))
        if r['result']!='valid':return -1
        return enter(k,a,b,terms[k,r['word']],r['sign'])
    def empirical(r,w):
        k,a,b=(r[j]for j in ('kind','a','b'))
        j=terms[k,w]
        return enter(k,a,b,j,pol[a,b][j])
    by={(r['arm'],r['slot']):r for r in answers()if r['t']==t}
    match={k:{}for k in CROSS}
    log=[]
    for (arm,i),r in by.items():
        k,a,b=(r[j]for j in ('kind','a','b'))
        code=register(r)
        log.append(dict(slot=i,policy=arm,code=code))
        if arm==EFFORT and r['near']:options[OBJECT].append(empirical(r,r['near']))
        if code<0:continue
        options[arm].append(code)
        if arm!=EFFORT:continue
        if r['source']==OPEN:options[CHOICE].append(code)
        estimated=empirical(r,r['word'])
        options[REVERSE].append(estimated)
        # Preserve slot assignment even if the replacement declined to propose.
        replacements={WORD:estimated,NEAR:empirical(r,r['near']),RANK:top[k,min(a,b),max(a,b)],
              COVER:register(by[HIDDEN,i]),SKIP:register(by[VOID,i]),FIRST:register(by[OLD,i]),
              PASSED:register(by[HIDE,i])}
        for tag,w in replacements.items():match[tag].setdefault(str(code),w)
    ids=[dict(kind=k,a=a,b=b,idx=j,word=names[j][1],sign=s)for k,a,b,((j,s),)in pool]
    for tag in CROSS:
        assert set(map(int,match[tag]))==set(options[EFFORT])
        for orig,q in match[tag].items():
            if q<0:
                assert tag in (COVER,SKIP,FIRST,PASSED)
                continue
            u,v=ids[int(orig)],ids[q]
            assert u['a']==v['a']and u['b']==v['b']
            if tag not in (FIRST,PASSED):assert u['kind']==v['kind']
            if tag==WORD:assert u['idx']==v['idx']
    return dict(ids=ids,through=end,names=digest(names),options={k:list(dict.fromkeys(v))for k,v in options.items()},
        matched=match,log=log)

def spec():
    return dict(seed=SEED,seeds=list(SEEDS),file=sha(Path(__file__)),inputs=sha(QUERIES),
        original=sha(SUMMARY),contrast=list(CROSS),options=list(POOL),from_terms=sha(EXTRA/'0'/'complete.json'),
        limit=MAXIMUM,ridge=RIDGE,minimum=MIN,accepted=ENOUGH,
        modules=[sha(Path(m.__file__))for m in
        (value_singlewriter,value_singlelesson,value_counterretain,value_counterread)])


@lru_cache(1)
def profile():
    cfg=spec();tic=monotonic()
    if not PRICES.exists():
        data={}
        for t in TASKS:
            if t not in eligible():continue
            d=arrange(t)
            print(utc(),t,len(d['ids']),len(d['options'][EFFORT]),len(d['options'][WIDE]),flush=True)
            data[t]=d
        publish(PRICES,dict(cfg=cfg,items=data,digest=digest(data),seconds=monotonic()-tic,utc=utc()))
    r=read(PRICES)
    assert r['cfg']==cfg and r['digest']==digest(r['items'])
    return r['items']


def predictions(p,y,old,w,x,ids):
    r=components(p,y,old,w,x)
    ab=pairs(p.shape[1])
    i=np.array([v['idx']for v in ids],int)
    j=np.array([ab.index((v['a'],v['b']))for v in ids],int)
    signs=np.array([v['sign']for v in ids],int)
    # If the settled direction is contrary to the agent's claim, it is never silently reversed.
    beta=r['beta'][i,j]
    signed=beta*signs>0
    shift=np.where(signed[None,:,None],r['contrast'][:,i,j,None]*r['d'][j][None],0.)
    ready=r['known'][:,i]
    assert not shift[~ready].any()
    return dict(hit=ready,known=np.isfinite(x[:,i]),shift=shift,aligned=np.broadcast_to(signed,ready.shape))


def record(t):
    z=combine(t);p=z['p'].mean(0)
    names,all_=measures(t);x=all_[z['ix']]
    h=profile()[t];ids=h['ids'];n=len(ids)
    assert h['names']==digest(names)
    parts=[]
    for old,j in batches(z):
        if z['phase'][j[0]]==0:continue
        before=int(z['end'][old].max())
        assert h['through']<=before<z['times'][j].min()
        obs=predictions(p[old],z['y'][old],x[old],p[j],x[j],ids)
        d=subset_(z,j);credit=pay(d,obs['shift'])
        sign=direction(d['p'].mean(0),obs['shift'],PAIRWISE)
        assert not np.any((sign==0)&credit['active'])
        parts.append(credit|obs|dict(sign=sign,index=j,through=np.full(len(j),before)))
    r={k:np.concatenate([c[k]for c in parts])for k in parts[0]}
    d=subset_(z,r['index'])
    np.testing.assert_equal(d['ids'],prior(t,TRAIN)['ids'])
    assert (r['through']<d['times']).all()and r['active'].shape==(len(d['ids']),n)
    return r|dict(ids=d['ids'])


def value_trace(t,h):
    d=subset_(combine(t),h['index'])
    z=accepted(d,h)
    for j,r in enumerate(profile()[t]['ids']):
        a=z['delta'][:,j]
        yield dict(task=t,id=j,kind=r['kind'],word=r['word'],a=r['a'],b=r['b'],s=r['sign'],
            assigned=len(a),returned=int(h['known'][:,j].sum()),stable=int(h['hit'][:,j].sum()),
            consistent=int(h['aligned'][:,j].sum()),used=int(z['active'][:,j].sum()),
            benefit=float(z['gain'][:,j].sum()),net=float(a.sum()),flips=int(z['changed'][:,j].sum()))


@lru_cache(1)
def forward():
    tic=monotonic();cfg=spec()|dict(specification=sha(PRICES))
    if not LEDGER.exists():
        files={};rows=[]
        for t in profile():
            f=BOARD/(t+'.json');p=f.with_suffix('.npz')
            if not f.exists():
                h=record(t)
                write_file(p,h)
                publish(f,dict(spec=cfg,archive=sha(p),log=list(value_trace(t,h))))
            u=read(f)
            assert u['spec']==cfg and u['archive']==sha(p)
            rows+=u['log'];files[t]=sha(f)
            print(utc(),t,len(u['log']),round(monotonic()-tic,2),flush=True)
        publish(LEDGER,dict(spec=cfg,files=files,table=table(LEDGER.with_suffix('.csv'),rows),
             seconds=monotonic()-tic,utc=utc()))
    m=read(LEDGER)
    assert m['spec']==cfg and m['table']==sha(LEDGER.with_suffix('.csv'))
    return m


@lru_cache(7)
def training(t):
    f=BOARD/(t+'.json')
    assert forward()['files'][t]==sha(f)and read(f)['archive']==sha(f.with_suffix('.npz'))
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as a:return dict(a)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('job',choices=('prepare','fit'))
    a=p.parse_args()
    if a.job=='prepare':
        for lag in CLOCKS:
            for name in TASKS:
                if name in eligible():measures(name,lag)
        profile()
    else:print(utc(),forward()['seconds'])
