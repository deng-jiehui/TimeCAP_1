"""Learn what a visible report adds to native location and dispersion after conditioning on the original predictor."""
from value_unite import (BASE,TASKS,OUT,SEED,SEEDS,DB,Path,read,publish,table,sha,digest,utc,ALL,monotonic,
        np,Counter,defaultdict,lru_cache,ArgumentParser,closing,sqlite3,Vectors,store,combined,joint,unique,
        stamp as materials,data)
from value_spine import (DF,PRECISION,CONFIG,stamp as background,load)
from value_data import DAY
from value_twins import MIN,standard
from value_lens import previous
from scipy.linalg import eigh,solve
from scipy.special import stdtr,stdtrit
import value_spine,value_unite,value_twins

DIR=BASE/'native'
STAGES=ALL[1:]
EPS=1.e-10
VIEWS=('header','writing','table','both','coarse')
COLUMNS=('ix','doc','passage','full','title','group','ref','time')
RANK=CONFIG.text_dim


def history(t,stage):
    phase=[unique(t,s)for s in previous(stage)]
    old={k:np.concatenate([d[k]for d in phase]) for k in COLUMNS}
    cur=unique(t,stage)
    first=joint(t,stage)[0]['times'].min()
    ctx=load(t,stage)
    m=int(ctx['m'])
    ok=old['ix']<m
    settled={k:v[ok]for k,v in old.items()}
    assert data(t)['end'][settled['ix']].max()<first
    assert cur['ix'].min()>=m
    assert not (set(cur['ix'])&set(settled['ix']))
    return ctx,settled,cur


def principal(train,now,w,rank=RANK):
    """Compress only against the past. Hold the basis fixed when another question is evaluated."""
    mean=np.average(train,weights=w,axis=0)
    x=train-mean
    a=x*np.sqrt(w[:,None])
    n,d=a.shape
    order=min(n,d)
    gram=a@a.T if n<d else a.T@a
    eig,basis=eigh(gram,subset_by_index=(max(0,order-rank),order-1),check_finite=True)
    keep=eig>1.e-7
    if not np.any(keep):return None
    b=basis[:,keep]
    if n<d:b=(a.T@b)/np.sqrt(eig[keep])
    return x@b,(now-mean)@b


def weights(ix):
    # Each historical decision is worth a total of one, even if several distinct stories were available.
    return 1./np.bincount(ix)[ix]


def coordinates(old,now,h,i,lookup,facts,clocks):
    past=old['ix'][h];current=now['ix'][i]
    mass=weights(past)
    def embed(k):
        a,b=(np.stack([lookup[x]for x in keys]).astype(float)for keys in (old[k][h],now[k][i]))
        return principal(a,b,mass)
    def cycle(d,j):
        date=d['time'][j]/DAY
        age=clocks[d['ix'][j]]/DAY-date
        assert (age>0).all()
        return np.column_stack([np.log1p(age),np.sin(date*2*np.pi/365.25),np.cos(date*2*np.pi/365.25),
              np.sin(date*2*np.pi/7.),np.cos(date*2*np.pi/7.),np.sin(date*2*np.pi),np.cos(date*2*np.pi)])
    meta=(cycle(old,h),cycle(now,i))
    def fields(d,j):
        result=[]
        for r in j:
            ref=d['ref'][r]
            if ref:
                f=facts[ref]
                assert f['key']==d['doc'][r]and f['passage']==d['passage'][r] and f['time']==d['time'][r]
                result.append(f['fields'])
            else:result.append({})
        return result
    table_=standard(fields(old,h),fields(now,i))
    current_=np.zeros(len(i),bool)if table_ is None else table_[2]
    numeric=None if table_ is None else table_[:2]
    return dict(when=meta,heading=embed('title'),text=embed('full'),values=numeric),current_


def normalize(pair,w):
    if pair is None:return
    a,b=pair
    mu=np.average(a,weights=w,axis=0)
    sd=np.sqrt(np.average((a-mu)**2,weights=w,axis=0))
    valid=sd>1.e-7
    if not valid.any():return
    def norm(x):return ((x[:,valid]-mu[valid])/sd[valid]).clip(-4.,4.)/np.sqrt(valid.sum())
    return norm(a),norm(b)


def stack(groups,n,l):
    blocks=[a for a in groups if a is not None]
    if not blocks:return np.zeros((n,0)),np.zeros((l,0))
    return (np.column_stack([r[0]for r in blocks]),np.column_stack([r[1]for r in blocks]))


def conditioned(pair,w,er,context=None):
    """Ridge partial regression. Never infer a missing number from a later correction."""
    x,u=pair
    if x.shape[1]==0:return np.zeros((len(u),2))
    if context is not None:
        a,b=context
        wd=a.T*w
        h=solve(wd@a+PRECISION*np.eye(a.shape[1]),wd@x,assume_a='pos')
        x=x-a@h;u=u-b@h
    diff=x.T*w
    coeff=solve(diff@x+PRECISION*np.eye(x.shape[1]),diff@er,assume_a='pos')
    return u@coeff


def slopes(ctx,old,now,h,i,pairs,visible):
    a,b=old['ix'][h],now['ix'][i]
    freq=weights(a)
    n,l=len(a),len(b)
    m=int(ctx['m'])
    assert np.max(a)<m<=np.min(b)
    outputs=defaultdict(list)
    for s in range(len(SEEDS)):
        w=ctx['w'][s,a]*freq
        w=w*(freq.sum()/w.sum())
        blocks={k:normalize(v,w)for k,v in pairs.items()}
        # Control the same history, velocity, forecast summary and fixed context. The public
        # headline and timing then enter the conditioning set for estimating the body's increment.
        xs=ctx['x'][s]
        prior=(xs[a],xs[b])
        base=stack((blocks['when'],blocks['heading']),n,l)
        x=stack((prior,base),n,l)
        target=ctx['errors'][s,a]
        sigma=ctx['sigma'][s,b-m]
        empty=np.zeros((len(b),2))
        def run(key,values,against=x):
            v=conditioned(values,w,target,against)if values is not None else empty.copy()
            v[:,0]/=sigma
            if key=='table':v[~visible]=0.
            assert np.isfinite(v).all()
            outputs[key].append(v)
        run('header',base,prior)
        run('writing',blocks['text'])
        run('table',blocks['values'])
        run('both',stack((blocks['text'],blocks['values']),n,l))
        run('coarse',stack((blocks['text'],blocks['values']),n,l),None)
    return {k:np.stack(v)for k,v in outputs.items()}


def dedupe(d,h):
    # Keep the first time each actual paragraph could be paid for, independent of request popularity.
    _,j=np.unique(d['passage'][h],return_index=True)
    return h[np.sort(j)]


def fit(t,stage,lookup):
    ctx,old,now=history(t,stage)
    facts=combined()['facts']
    clocks=data(t)['times']
    n=len(now['ix'])
    out={k:np.zeros((len(SEEDS),n,2))for k in VIEWS}
    status={k:np.zeros(n,bool)for k in ('eligible','numeric','repeated')}
    rows=[]
    for g in sorted(set(now['group'])):
        i=np.flatnonzero(now['group']==g)
        h=dedupe(old,np.flatnonzero(old['group']==g))
        m=len(np.unique(old['ix'][h]))
        match=np.isin(now['passage'][i],old['passage'][h])
        status['repeated'][i]=match
        row=dict(task=t,category=g,origins=m,historical=len(h),current=len(i),
                 covered=0,fields=0,recurring=int(match.sum()))
        if m>=MIN:
            pairs,visible=coordinates(old,now,h,i,lookup,facts,clocks)
            result=slopes(ctx,old,now,h,i,pairs,visible)
            for key,v in result.items():out[key][:,i]=v
            status['eligible'][i]=True
            status['numeric'][i]=visible
            row.update(covered=len(i),fields=int(visible.sum()))
        rows.append(row)
    return dict(**out,**status,ids=now['ids'],ix=now['ix']),rows


def stamp(stage):return DIR/stage/'complete.json'


def spec(stage):
    return dict(stage=stage,script=sha(Path(__file__)),background=sha(background(stage)),seed=SEED,
          documents=[sha(materials(s))for s in previous(stage)+(stage,)],precision=PRECISION,df=DF,
          threshold=MIN,rank=RANK,seeds=list(SEEDS),
          inputs=[sha(Path(m.__file__))for m in (value_unite,value_spine,value_twins)])


def run(stages):
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql:
        lookup=Vectors(sql)
        for stage in stages:
            tic=monotonic()
            cfg=spec(stage)
            f=stamp(stage)
            if f.exists():
                for t in TASKS:bank(t,stage)
                continue
            assert not (OUT/'frozen.json').exists()
            rows=[];files={}
            for t in TASKS:
                q=f.parent/(t+'.npz')
                info=q.with_suffix('.json')
                if not info.exists():
                    values,stats=fit(t,stage,lookup)
                    publish(info,dict(spec=cfg,sha=store(q,values),rows=stats))
                entry=read(info)
                assert entry['spec']==cfg and entry['sha']==sha(q)
                rows.extend(entry['rows']);files[t]=sha(info)
                print(stage,t,sum(r['covered']for r in entry['rows']),round(monotonic()-tic,1))
            publish(f,dict(spec=cfg,files=files,counts=table(f.parent/'counts.csv',rows),
                       seconds=monotonic()-tic,utc=utc()))


@lru_cache(21)
def bank(t,stage):
    f=stamp(stage)
    a=read(f);path=f.parent/(t+'.npz')
    q=path.with_suffix('.json')
    assert a['spec']==spec(stage) and a['files'][t]==sha(q) and sha(path)==read(q)['sha']
    with np.load(path,allow_pickle=False)as d:v=dict(d)
    x=unique(t,stage)
    np.testing.assert_array_equal(x['ix'],v['ix'])
    np.testing.assert_array_equal(x['ids'],v['ids'])
    return v


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    run(p.parse_args().stages)
