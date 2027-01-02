"""Estimate a full answer's incremental value by chronological replay with common, bounded readers."""
from value_replybank import (SEED,SEEDS,TASKS,OUT,CACHE,SETUP,DAY,AIR,H,FMT,UTC,ADDRESS,date,datetime,
    timedelta,ArgumentParser,sha,sha256,read,Path,publish,digest,utc,table,save,np,data,lru_cache,Counter,
    defaultdict,requests,io,re,zipfile,monotonic,sleep,SITES,REGIONS,locations,QUANT,PRODUCTS,CACHE_,
    ARCHIVE,OUTPUT,MARK,BEFORE,MINUTE,file,validated,raw,
    LAG,Issue,seconds,clean,issue,late,receipt,verify,records,
    GROUPS,SIGNED,LEVELS,geography,matrix,save_npz,
    district,stations,signals,ticket,CHECK,EXTRA,
    ISSUED,OBSERVED,TAG,ASSET,DERIVATIVE,TURN,LAGS,OFFERS,ABOUT,mark,offer,responses)
from value_incrementbook import (training,stats,vote,SPEC,informative,STAMP,state,posterior,base,PRIOR,
       PRIMARY,CLOUD,EARLY,TRAIN,CLOSE,PHASES,UNIT,EPSILON,SPACE,MATCHED,entrance,ledger,cuts,subset,
       MAXIMUM,moved,bids,PURCHASE,TOL,possible,ENOUGH,weights,amounts,pay,metadata,write_file)
from value_assimilate import normal,MIN,EPS,RIDGE
from value_actionloss import control,START,TRAIN_WIDTH
from value_data import permutation
from scores import matrices
import value_incrementbook,value_replybank,value_actionloss,value_assimilate

STAGES=(EARLY,TRAIN)
ROOT_=OUTPUT/'answer_loss'
FIRST_PASS=ROOT_/'screen.json'
ALIGNED=ROOT_/'training.json'
PANEL=('p','pred','off','slope')
DATES=('ids','ix','times','start','end')
EPS_ABS=1.e-9


def prior(t,s):
    if s==EARLY:return state(t,s)
    return entrance(t,s)


@lru_cache(7)
def combine(t):
    z=prior(t,EARLY);e=prior(t,TRAIN)
    before=z['end']<min(e['times'])
    after=e['end']<min(prior(t,CLOSE)['times'])
    d={k:np.concatenate([z[k][:,before],e[k][:,after]],axis=1)for k in PANEL}
    d.update({k:np.concatenate([z[k][before],e[k][after]])for k in DATES})
    assert len(np.unique(d['ids']))==len(d['ix'])and np.all(np.diff(d['times'])>=0)
    d['phase']=np.concatenate([np.zeros(before.sum(),int),np.ones(after.sum(),int)])
    d['y']=training(t)[d['ix']]if t in informative()else np.full(len(d['ix']),-1,int)
    return d


def select(z,which):
    return {k:v[:,which]if k in PANEL else v[which]for k,v in z.items()}


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),gates=sha(STAMP),data=sha(SETUP),
          anchor=sha(MATCHED),questions=sha(ABOUT),declarations=[sha(mark(s,0))for s in STAGES],
          penalty=RIDGE,minimum=MIN,cap=MAXIMUM,batch=UNIT,warm=[START,TRAIN_WIDTH],
          parents=[sha(Path(m.__file__))for m in (value_incrementbook,value_replybank,value_actionloss,
                   value_assimilate)])


def screen():
    f=FIRST_PASS;spec=cfg();tic=monotonic()
    if f.exists():eligible();return
    rows=[]
    for t in TASKS:
        z=combine(t)
        # Screening of the frozen predictor only. Labels of a negative control do not enter the policy.
        y=training(t)[z['ix']];n=z['p'].shape[-1];q=vote(z['pred'],n)
        f1,kappa,ba=matrices(y,q[None],n,np.ones((1,len(q))))[0,0,:3]
        m=permutation(y,q,n)
        active=t in informative()and m['role']=='informative'and kappa>0. and len(q)>30
        rows.append(dict(task=t,rows=len(q),macro_f1=float(f1),kappa=float(kappa),ba=float(ba),
             active=active,**m))
        print(utc(),t,kappa,ba,m,flush=True)
    publish(f,dict(spec=spec,table=table(f.with_suffix('.csv'),rows),eligible=[u['task']for u in rows if u['active']],
         seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def eligible():
    m=read(FIRST_PASS)
    assert m['spec']==cfg()and m['table']==sha(FIRST_PASS.with_suffix('.csv'))
    return frozenset(m['eligible'])


@lru_cache(7)
def records(t):
    z=combine(t)
    old,new=[responses(t,s)for s in STAGES]
    np.testing.assert_array_equal(old['offset'],new['offset'])
    samples=np.concatenate([old['ix'],new['ix']])
    i=np.searchsorted(samples,z['ix'])
    np.testing.assert_array_equal(samples[i],z['ix'])
    for k in ('ids','times'):
        np.testing.assert_array_equal(np.concatenate([old[k],new[k]])[i],z[k])
    x=np.concatenate([old['x'],new['x']])[i]
    return x,old['offset']


def packets(offset):
    return [slice(a,b)for a,b in zip(offset,offset[1:])]


def valid(x,offset):
    return np.column_stack([np.any(np.isfinite(x[:,h]),axis=1)for h in packets(offset)])


def centered(train,x,p,measures):
    features,ok=normal(x,measures)
    return control(train,p,features,ok)


def response(v,x,applied,y):
    # Fisher step for an entire report; same regularization and joint norm cap as one scalar.
    n,k=v.shape;m=x.shape[1]
    if not np.any(x)or not np.any(applied):return np.zeros((len(applied),k))
    covariance=np.eye(k)[None]*v[:,None,:]-v[:,:,None]*v[:,None,:]
    gradient=x.T@(np.eye(k)[y]-v)
    information=np.einsum('na,nb,nij->aibj',x,x,covariance,optimize=True).reshape(m*k,m*k)
    coef=np.linalg.solve(information+RIDGE*np.eye(k*m),gradient.ravel()).reshape(m,k)
    out=applied@coef
    assert np.max(abs(out.sum(-1)),initial=0.)<1.e-6
    return out/np.maximum(1.,np.max(abs(out),axis=-1,keepdims=True)/MAXIMUM)


def apply(train,y,x,p,measurements,offset):
    assert np.all((y>=0)&(y<train.shape[-1]))
    a=centered(train,x,p,measurements);u=len(y)
    d=np.stack([response(train,a[:u,h],a[u:,h],y)for h in packets(offset)],axis=1)
    hit=valid(measurements,offset)
    assert not np.any(d[~hit])and np.isfinite(d).all()
    return d,hit


def batches(z):
    for phase in (0,1):
        ix=np.flatnonzero(z['phase']==phase)
        initial=len(ix)*START//TRAIN_WIDTH if phase==0 else 0
        while initial and initial<len(ix)and z['times'][ix[initial]]==z['times'][ix[initial-1]]:initial+=1
        ix=ix[initial:]
        for v in cuts(select(z,ix)):
            use=ix[v]
            older=np.flatnonzero(z['end']<z['times'][use[0]])
            assert len(older)>=MIN and max(older)<min(use)
            yield older,use


def replay(t):
    z=combine(t)
    x,offset=records(t)
    p=z['p'].mean(0)
    logs=[]
    for use,pos in batches(z):
        d,h=apply(p[use],z['y'][use],x[use],p[pos],x[pos],offset)
        logs.append(dict(index=pos,through=np.full(len(pos),max(z['end'][use])),shift=d,hit=h))
    raw={k:np.concatenate([r[k]for r in logs])for k in logs[0]}
    a=select(z,raw['index'])
    assert np.all(raw['through']<a['times'])
    values=pay(a,raw['shift'])
    return raw|dict(ids=a['ids'],phase=a['phase'],**values)


def audit(t,record):
    rows=[]
    for g in (0,1):
        use=record['phase']==g
        for j,s in enumerate(offer()[t]):
            f=lambda k:record[k][use,j]
            net=f('net')
            rows.append(dict(task=t,phase=g,key=s['key'],category=s['kind'],days=int(use.sum()),
               observed=int(f('hit').sum()),used=int(f('active').sum()),brier=float(f('brier').sum()),
               net=float(net.sum()),gain=float(np.maximum(net,0.).sum()),loss=float(np.maximum(-net,0.).sum())))
    return rows


def enabled(t):return t in eligible()and bool(offer()[t])


def learn():
    tic=monotonic();screen();spec=cfg()
    if ALIGNED.exists():history();return
    rows=[];labels={}
    for t in TASKS:
        if not enabled(t):continue
        f=ROOT_/(t+'.json');q=f.with_suffix('.npz')
        if not f.exists():
            x=replay(t)
            write_file(q,x)
            publish(f,dict(spec=spec,file=sha(q),rows=audit(t,x)))
        d=read(f);assert d['spec']==spec and d['file']==sha(q)
        rows+=d['rows'];labels[t]=sha(f)
        print(utc(),t,len(d['rows']),round(monotonic()-tic,1),flush=True)
    publish(ALIGNED,dict(spec=spec,screen=sha(FIRST_PASS),files=labels,rows=table(ALIGNED.with_suffix('.csv'),rows),
            seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def history():
    d=read(ALIGNED)
    assert d['spec']==cfg()and d['screen']==sha(FIRST_PASS)and d['rows']==sha(ALIGNED.with_suffix('.csv'))
    return d


@lru_cache(7)
def earned(t):
    d=history();f=ROOT_/(t+'.json');q=f.with_suffix('.npz')
    if t not in d['files']:return {}
    assert d['files'][t]==sha(f)and read(f)['file']==sha(q)
    with np.load(q,allow_pickle=False)as m:return dict(m)


def current(t,s,lag=0):
    assert s in PHASES
    z=prior(t,s);p=z['p'].mean(0)
    if not enabled(t):
        return np.zeros((len(p),0,p.shape[1])),np.zeros((len(p),0),bool)
    a=combine(t);x,b=records(t)
    now=responses(t,s,lag)
    np.testing.assert_array_equal(now['ids'],z['ids'])
    np.testing.assert_array_equal(now['offset'],b)
    assert np.all(a['end']<min(z['times']))
    return apply(a['p'].mean(0),a['y'],x,p,now['x'],b)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=('screen','learn'));r=p.parse_args()
    if r.stage=='screen':screen()
    else:learn()
