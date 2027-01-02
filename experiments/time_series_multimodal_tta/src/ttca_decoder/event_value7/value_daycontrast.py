"""Separate date-level opportunity from the conditional advantage of one particular query."""
from value_offerspace import (DESK,MARKET,STAGES,SEED,SEEDS,TASKS,sha,Path,read,publish,digest,
        TRAIN,CLOSE,utc,np,ArgumentParser,Counter,monotonic,lru_cache,prior,check,catalog,cases,ANON,
        FULL,MODES,bank,finished,mark,STORE,SPLIT,GAIN,FIX,PERMUTE,readback,observed,group,features,
        table,HOME,BASE,SEQUENCE,SIGNALS,NU,arrays,verify,write_file)
from scipy.linalg import solve
import value_offerspace

REG=1.
NUMERIC='statistics'
IDENTITY='identifier'
CHANNELS=(FULL,ANON,NUMERIC,IDENTITY)
FEATURES=('all','average','within')
TRIAL='daycontrast'
DEV='development'
FROZEN='reserved'
STEPS=(DEV,FROZEN)
PERCENTAGES=(60,80,100)


def plan(fit,until,which):
    # No cross validation. A later forecast can never supply a label to an earlier one.
    groups=group(fit);d=[]
    for start,test in which:
        ready=[row for row in groups if until[row].max()<start]
        if not ready:raise ValueError('no historical actions')
        d.append(dict(time=int(start),last=int(max(until[r].max()for r in ready)),train=ready,test=test))
    return d


def episodes(phase):
    fit=catalog(TRAIN);cal=catalog(CLOSE)
    y=arrays('rewards')['end']
    if phase==FROZEN:
        n=len(fit);a=readback()['plans']
        whens=[(job['cut'],[[n+i for i in row]for row in group(cal)
                   if cal[row[0]]['t']in job['tasks']])for job in a]
        p=plan(fit,y,whens)
        for v,d in zip(p,a,strict=True):
            assert sorted(i for r in v['train']for i in r)==sorted(d['actions'])
            assert sorted(i-n for r in v['test']for i in r)==sorted(d['forecast'])
        return p
    assert phase==DEV
    schedule=[]
    for lo,hi in zip(PERCENTAGES,PERCENTAGES[1:]):
        sessions={}
        for t in TASKS:
            r=[g for g in group(fit)if fit[g[0]]['t']==t]
            if not r:continue
            times=[fit[g[0]]['time']for g in r]
            assert all(w<z for w,z in zip(times,times[1:]))
            a,b=len(r)*lo//100,len(r)*hi//100
            sessions.setdefault(times[a],[]).extend(r[a:b])
        schedule.extend(sorted(sessions.items()))
    return plan(fit,y,schedule)


def layout(groups):
    size=np.array([len(v)for v in groups])
    assert len(groups)>0 and size.min()>=1
    order=np.concatenate(groups);ix=np.repeat(np.arange(len(size)),size)
    assert len(order)==len(np.unique(order))
    return order,ix,size


def reduce(z,size):
    return np.add.reduceat(z,np.r_[0,np.cumsum(size)[:-1]],axis=0)/size[:,None]


def residual(k,ix,size):
    # Rows are contiguous by decision, not necessarily ordered by calendar. Demean by each decision.
    avg=reduce(k,size)
    between=reduce(avg.T,size)
    return between,k-avg[ix,:]-avg[ix,:].T+between[ix[:,None],ix[None,:]]


def nugget(x,y,w):
    # Unit average squared norm. Regularization equals one date of evidence.
    trace=np.average(x.diagonal()[:len(w)],weights=w)
    if trace<NU:return np.zeros((len(x),y.shape[1]))
    g=x[:,:len(w)]/trace
    a=g[:len(w)].copy()
    a.flat[::len(a)+1]+=REG/w
    b=solve(a,y,assume_a='pos')
    return g@b


def project(k,y,w,intercept):
    assert len(y)==len(w)and len(k)>len(y)and k.shape[0]==k.shape[1]
    if not intercept:return nugget(k,y,w)
    b=w/w.sum()
    u=k[:,:len(w)]@b
    center=u[:len(w)]@b
    level=b@y
    a=k-u[:,None]-u[None,:]+center
    return level+nugget(a,y-level,w)


def solve_blocks(kernel,labels,ix,lengths,n):
    rows=lengths[:n];m=rows.sum()
    assert labels.shape[0]==m
    w=1./lengths[ix[:m]]
    mean=reduce(labels,rows)
    target=labels-mean[ix[:m]]
    between,within=residual(kernel,ix,lengths)
    average=project(between,mean,np.ones(n),True)[ix[m:]]
    centered=project(within,target,w,False)[m:]
    # Preserve the comparison against the free action and ensure each test contrast sums to zero.
    centered-=reduce(centered,lengths[n:])[(ix[m:]-n)]
    pooled=project(kernel,labels,w,True)[m:]
    return dict(all=pooled,average=average,within=centered)


@lru_cache(1)
def all_():return catalog(TRAIN)+catalog(CLOSE)


def gram(channel,order,w):
    if channel==IDENTITY:
        keys=np.array([all_()[i]['t']+'.'+str(all_()[i]['j'])for i in order])
        return (keys[:,None]==keys).astype(float)
    if channel==NUMERIC:
        x=features([all_()[i]for i in order])
        mean=np.average(x[:len(w)],axis=0,weights=w)
        sd=np.sqrt(np.average((x[:len(w)]-mean)**2,axis=0,weights=w))
        q=(x-mean)/np.where(sd>NU,sd,1.)
        return q@q.T
    assert channel in MODES
    u=arrays(channel)
    # Both orders are observed for all queries. Symmetric and antisymmetric representations get equal prior.
    return sum(u[k][np.ix_(order,order)].astype(float)for k in SEQUENCE)*.5


def training_targets(groups,deadline):
    z=arrays('rewards')
    keys=np.concatenate(groups)
    assert z['end'][keys].max()<deadline
    gain=z['y'][keys,:,0];net=z['y'][keys,:,1]
    perm=[]
    for j,seed in enumerate(SEEDS):
        rng=np.random.default_rng(seed)
        perm.append(z['y'][np.concatenate([rng.permutation(g)for g in groups]),j,0])
    return np.concatenate([gain,net,np.stack(perm,axis=1)],axis=1)


def one(step):
    train=step['train'];test=step['test'];n=len(train)
    order,ix,size=layout(train+test);m=int(size[:n].sum())
    assert step['last']<step['time']<=min(all_()[i]['time']for i in order[m:])
    y=training_targets(train,step['time'])
    w=1./size[ix[:m]]
    results={}
    for c in CHANNELS:
        k=gram(c,order,w)
        d=solve_blocks(k,y,ix,size,n)
        for key,val in d.items():
            scores=val.reshape(len(val),3,len(SEEDS))
            if key=='average':
                np.testing.assert_allclose(scores[:,0],scores[:,2],atol=1.e-9,rtol=1.e-7)
            for j,goal in enumerate((*SIGNALS,PERMUTE)):results[c+'_'+key+'_'+goal]=scores[:,j]
    return order[m:],results


def spec(phase):
    assert phase in STEPS
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),representations=sha(BASE),
        inputs=sha(Path(value_offerspace.__file__)),phase=phase,percentage=list(PERCENTAGES),
        penalty=REG,components=list(FEATURES),channels=list(CHANNELS))


def location(phase):return HOME/(phase+'.json')


def run(phase):
    verify()
    f=location(phase)
    if f.exists():fitted(phase);return
    start=monotonic();steps=episodes(phase)
    indices=[];scores={};config=spec(phase)
    for i,d in enumerate(steps):
        ix,s=one(d)
        indices.extend(ix)
        for k,v in s.items():scores.setdefault(k,[]).append(v)
        print(utc(),phase,i,len(d['train']),len(d['test']),d['last'],d['time'],round(monotonic()-start,1),flush=True)
    assert len(indices)==len(set(indices))
    perm=np.argsort(indices)
    scores={k:np.concatenate(v)[perm]for k,v in scores.items()}
    rows=np.array(indices)[perm]
    if phase==FROZEN:np.testing.assert_array_equal(rows,np.arange(len(catalog(TRAIN)),len(all_())))
    else:assert rows.max()<len(catalog(TRAIN))
    r=f.with_suffix('.npz')
    out=dict(rows=rows,**scores)
    if r.exists():
        with np.load(r,allow_pickle=False)as old:
            for k,v in out.items():np.testing.assert_allclose(old[k],v,rtol=1.e-9,atol=1.e-11)
    else:write_file(r,out)
    publish(f,dict(spec=config,plans=steps,values=sha(r),seconds=monotonic()-start,utc=utc()))


@lru_cache(2)
def fitted(phase):
    f=location(phase)
    r=read(f);assert r['spec']==spec(phase)and r['values']==sha(f.with_suffix('.npz'))
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as d:return dict(d)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=STEPS)
    run(p.parse_args().phase)
