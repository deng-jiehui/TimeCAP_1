"""Price executable questions on rolling, strictly older prefixes. Repeated expressions reuse one trace."""
from value_setwords import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,ROOM,REPO,re,NAMES,FUTURES,ASSETS,LAG,HORIZON,HOUR,
    MINUTE,SETUP,data,digest,save_npz,OUT,BASE,CLOCKS,POINT,WX,GROUP,CONTRACT,MARKET,SCHEMAS,
    PAPER,TYPES,COLUMNS,LAST,ROLL,LOCK,MAX_LAG,get,news,BLOCK,tokens,write_file,TRAIN,CLOSE,EARLY,
    PHASES,prior,combine,eligible,FIRST_PASS,STAMP,SPEC,batches,subset_,START,TRAIN_WIDTH,MIN,
    request,submit,settings,verify,REVISION,SYSTEM,LIMIT,fixed,ROOT,PLAN,DRAFT,FIELDS,MODES,FOCUS,
    IDEA,FIRST,REWRITE,VERSION,LENGTH,WORDS,eligible_rows,hints,context,plan,output,valid,topics,
    parse,Query,AGG,execute,WORDS_FILE,BASELINE,label,collect)
from value_replyprobe import (infer,pay,ENOUGH,amounts,MAXIMUM,RIDGE,UNIT,TOL,possible)
from value_replyorder import evaluate_actions,choose,price
from value_data import vote
from value_purchases import value
import value_setquery,value_setwords,value_replyprobe,value_replyorder,value_actionloss,value_incrementbook

INITIAL=ROOT/'first'
ESTIMATE='reserve'
RAW='generated'
FIX='normalized'
AUTO='mined'
INACTIVE='inactive'
FAILED='failed'
POINTS=('value','available','complete','matched')
EFFECTS=('numerator','denominator','brier','net','active','sign','shift')
NUMERICAL=('mean','range','max','min','std')
NUM_WORDS=40
QUANTILES=(.25,.5,.75)
MAP='mapping'
FEEDBACK='early'


def normalize(k,s):
    # No semantic repair or imputed field. Normalize alternatives to an indicator average only.
    x=s.strip().strip('\x60').strip().lower().removesuffix('.')
    if parse(k,x):return parse(k,x)
    m=re.fullmatch(r'mean\s*\(\s*1\s+if\s+([^()]+?)\s+else\s+0\s*\)',x)
    if m:x='rate '+m[1]
    x=re.sub(r'^rate\s+1\s+(?:if|where)\s+','rate ',x)
    m=re.fullmatch(r'rate\s*\(([^()]+)\)',x)
    if m:x='rate '+m[1]
    return parse(k,x)


def key(q):return q.kind+' '+q.text()


def lookup(code):
    k,z=code.split(' ',1);q=parse(k,z)
    assert q is not None and key(q)==code
    return q


def identifier(r):
    if valid(r['topic'])!='valid':return ''
    q=normalize(r['kind'],r['generated'])
    return key(q)if q else ''


@lru_cache(7)
def services(t):
    return tuple(dict.fromkeys(r['kind']for r in plan()[t].values()))


def prefix(t):
    z=combine(t)
    return z['ix'][next(batches(z))[0]]


def vocabulary(rows,selected):
    src=news();ids=np.unique(rows['position'][selected]);mat=src['mat'][ids].copy()
    df=mat.getnnz(axis=0)
    keys=[u for u,j in src['terms'].items()if u not in BLOCK and re.fullmatch(r'[a-z]{3,}',u)
          and df[j]>0 and df[j]<len(ids)]
    return sorted(keys,key=lambda u:(-int(df[src['terms'][u]]),u))[:NUM_WORDS]


def mechanical(t,k):
    d=get(t,k);use=eligible_rows(d,prefix(t))
    options=[]
    for j,name in enumerate(COLUMNS[k]):
        a=d['x'][use,j];a=a[np.isfinite(a)]
        if len(a)<2 or np.ptp(a)==0:continue
        for op in NUMERICAL:options.append(op+' '+name)
        for b in set([0.,*np.quantile(a,QUANTILES)]):
            if a.min()<=b<a.max():options.append('rate '+name+'>'+format(b,'.6g').rstrip('.'))
    if k==PAPER:
        for term in vocabulary(d,use):
            f='@'+term
            options.extend(['rate '+f+'>0','mean '+f])
    ids=set()
    for code in sorted(set(options)):
        q=parse(k,code)
        if q:ids.add(key(q))
    return sorted(ids)


def archive(t,programs,delay=0):
    # Use the signed data at each cutoff, with no outcome or request result available to the scheduler.
    cols=[execute(t,lookup(name),delay)for name in programs]
    return {k:np.column_stack([d[k]for d in cols])for k in POINTS}


def trajectory(t,signals,period):
    assert period in (0,1)
    z=combine(t);p=z['p'].mean(0)
    x=signals[z['ix']]
    costs=[]
    for older,j in batches(z):
        if z['phase'][j[0]]!=period:continue
        assert np.all(z['phase'][j]==period)
        assert max(z['end'][older])<min(z['times'][j])
        h,ok=infer(p[older],z['y'][older],x[older],p[j],x[j])
        costs.append(dict(index=j,through=np.full(len(j),max(z['end'][older]),int),shift=h,hit=ok))
    if not costs:raise ValueError('insufficient earlier history')
    d={k:np.concatenate([a[k]for a in costs])for k in costs[0]}
    a=subset_(z,d['index'])
    assert np.all(d['through']<a['times'])and not np.any(d['shift'][~d['hit']])
    return d|dict(ids=a['ids'],**pay(a,d['shift']))


def records(t,programs,cards,h):
    z=subset_(combine(t),h['index'])
    np.testing.assert_array_equal(z['ids'],h['ids'])
    d=evaluate_actions(z,h,np.ones((len(programs),2)))
    for j,c in enumerate(programs):
        q=lookup(c);source=cards['value'][z['ix'],j]
        observed=np.isfinite(source);n=int(observed.sum());g=d['delta'][:,j]
        assert not (d['active'][:,j]&~observed).any()
        yield dict(t=t,kind=q.kind,index=j,q=c,steps=len(source),received=n,
                   distinct=int(len(np.unique(source[observed]))),updated=int(d['active'][:,j].sum()),
                   changed=int(d['changed'][:,j].sum()),net=float(g.sum()),fixes=float(np.maximum(0,g).sum()),
                   harms=float(-np.minimum(0,g).sum()),gain=float(d['gain'][:,j].sum()))


def specification():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),catalog=sha(LOCK),
        components=[sha(Path(v.__file__))for v in (value_setquery,value_setwords,value_replyprobe,
           value_replyorder,value_actionloss,value_incrementbook)],ideas=sha(BASELINE),minimum=MIN,
        shrinkage=RIDGE,batch=UNIT,cap=MAXIMUM,required=ENOUGH)


def note(folder):return folder/'complete.json'


def write(folder,t,programs,cfg,period):
    assert len(set(programs))==len(programs)and programs
    f=folder/(t+'.json');a=f.with_suffix('.npz')
    if not f.exists():
        u=archive(t,programs)
        r=trajectory(t,u['value'],period)
        write_file(a,dict(r,**u))
        stats=list(records(t,programs,u,r))
        publish(f,dict(config=cfg,file=sha(a),names=programs,summary=stats,phase=period))
    m=read(f)
    assert m['config']==cfg and m['file']==sha(a)and m['names']==programs and m['phase']==period
    return sha(f),m['summary']


def scope(t):
    requests={identifier(r)for r in collect()if r['t']==t}-{''}
    market={v for k in services(t)for v in mechanical(t,k)}
    return sorted(requests|market)


def run():
    tic=monotonic();cfg=specification()
    f=note(INITIAL)
    if f.exists():check();return
    rows=[];files={}
    for t in TASKS:
        if not services(t):continue
        requests=scope(t)
        files[t],stats=write(INITIAL,t,requests,cfg,0)
        rows+=stats
        print(utc(),t,len(requests),round(monotonic()-tic,1),flush=True)
    publish(f,dict(config=cfg,table=table(f.with_suffix('.csv'),rows),files=files,
                utc=utc(),seconds=monotonic()-tic))


def validate(folder,cfg):
    f=note(folder)
    d=read(f)
    assert d['config']==cfg and d['table']==sha(f.with_suffix('.csv'))
    return d


@lru_cache(1)
def check():return validate(INITIAL,specification())


def load(folder,t,rec):
    if t not in rec['files']:return [],{}
    p=folder/(t+'.json');f=p.with_suffix('.npz')
    assert rec['files'][t]==sha(p)
    d=read(p)
    assert d['file']==sha(f)and d['config']==rec['config']
    with np.load(f,allow_pickle=False)as g:return d['names'],dict(g)


@lru_cache(7)
def earlier(t):return load(INITIAL,t,check())


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
