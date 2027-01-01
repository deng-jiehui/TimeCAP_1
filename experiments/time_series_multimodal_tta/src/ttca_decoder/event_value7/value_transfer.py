"""Learn portable event effects from settled environments with identical response semantics."""
from value_anchor import (SEED,SEEDS,TASKS,AREA,OUT,read,publish,table,monotonic,utc,lru_cache,digest,
       Counter,Path,sha,ArgumentParser,np,combined,literal,features,lead,store,training,load)
from value_response import (STAGES,stamp as receipt,defaultdict,DAY)
from value_tracks import joint,previous,strips,SPEC,MIN,REG
from value_consistency import raw
from scipy.special import log_softmax
from scipy.optimize import minimize
import value_response,value_tracks

BASE=AREA/'transfer'
VERSION=('domestic','peers','common','balanced','concordant','raw','random','year')
CAP=2.
TOL=1.e-9
RIDGE=8.


def peers(t):
    return [other for other in TASKS if SPEC[t]['classes']==SPEC[other]['classes']]


def adjust(z):
    p=z['p'].mean(0)
    gap=lead(z)
    time=z['times']/DAY/365.2425*(np.pi*2.)
    # All controls must be available before a search. No publication identity or response enters them.
    return np.column_stack([np.ones(len(p)),p,p**2,gap,np.sin(time),np.cos(time)])


def articles(uid,deadline):
    index=combined();docs,offered=strips()
    for ident in literal(index,uid).values():
        item=index['facts'][ident]
        assert item['time']<deadline
        if item['fields']:yield item['kind'],item['passage'],item['time'],item['fields']
    for key in offered.get(uid,()):
        d=docs[key]
        assert d['ts']<deadline
        yield d['channel'],d['content'],d['ts'],features(key)


@lru_cache(21)
def settled(t,s,first):
    # Cohorts with a common target can have different calendars. Check settlement on both clocks.
    sources=defaultdict(list)
    ids=[];p=[];context=[];labels=[];ends=[];clocks=[]
    seen=set()
    for part in previous(s):
        z=joint(t,part)[0]
        idx=np.flatnonzero(z['end']<first)
        if not len(idx):continue
        p.append(z['p'][:,idx].mean(0));context.append(adjust(z)[idx])
        labels.extend(training(t)[z['ix'][idx]])
        ends.extend(z['end'][idx]);clocks.extend(z['times'][idx])
        for i in idx:
            uid=z['ids'][i];j=len(ids);ids.append(uid)
            candidates=sorted(articles(uid,z['times'][i]),key=lambda item:(-item[2],item[0],item[1]))
            for family,identity,ts,fields in candidates:
                if (family,identity)in seen:continue
                seen.add((family,identity))
                sources[family].append((j,fields))
    if not ids:return None
    assert max(ends)<first and len(set(ids))==len(ids) and np.all(np.diff(clocks)>0)
    return dict(p=np.concatenate(p),x=np.concatenate(context),y=np.asarray(labels),end=max(ends),ids=ids,
                 entries=dict(sources),times=np.asarray(clocks))


def present(t,s):
    z,_,_,d=load(t,s)
    index=combined()
    docs=strips()[0]
    mapping=[literal(index,uid)for uid in z['ids']]
    groups=defaultdict(list)
    for j,(i,k,b,origin)in enumerate(zip(*(d[q]for q in ('i','key','body','source')),strict=True)):
        if origin=='temporal':
            r=docs[k]
            assert r['content']==b
            groups[r['channel']].append((j,i,features(k)))
        elif origin=='printed':
            r=index['facts'][mapping[i][k,b]]
            assert r['passage']==b
            if r['fields']:groups[r['kind']].append((j,i,r['fields']))
    return z,d,groups


def design(rows,keys):
    return np.array([[v.get(k,np.nan)for k in keys]for v in rows],float).reshape(len(rows),len(keys))


def cdf(x,u):
    """Encode only values observed in a past environment. Never rank an article against future answers."""
    v=np.r_[x,u];active=np.zeros_like(v,bool)
    for j in range(x.shape[1]):
        history=x[np.isfinite(x[:,j]),j]
        if len(history)<MIN or np.ptp(history)<TOL:continue
        a=np.sort(history);mask=np.isfinite(v[:,j])
        ranks=a.searchsorted(v[mask,j],side='left')+a.searchsorted(v[mask,j],side='right')
        v[mask,j]=np.sqrt(3.)*(ranks/len(a)-1.)
        active[:,j]=mask
    v[~active]=0.
    return v,active


def contrast(current,forecast,x,future,weights):
    v,active=cdf(x,future)
    n=len(x);m=current.shape[1]
    assert len(forecast)==len(future)
    # Contrasts in an unreported field are identically zero. A missing value must not reveal a decision.
    root=np.sqrt(weights)[:,None]
    beta=np.linalg.solve((current*root).T@(current*root)+np.eye(m)*1.e-4,
                         (current*root).T@(v[:n]*root))
    expectation=np.r_[current,forecast]@beta
    residual=np.where(active,(v-expectation).clip(-3.,3.),0.)
    year=np.where(active,expectation.clip(-3.,3.),0.)
    return residual,v,year


def profile(h,g,keys,current=None,inputs=None):
    rows=h['entries'][g]
    i=np.array([j for j,_ in rows])
    w=1./np.bincount(i)[i]
    used=np.unique(i)
    assert abs(w.sum()-len(used))<1e-6
    x=design([v for _,v in rows],keys)
    u=design([]if inputs is None else inputs,keys)
    before=h['x'][i]
    future=h['x'][:0]if current is None else current
    contrast_,raw_,expected=contrast(before,future,x,u,w)
    # Average the total amount of evidence per observation across fields.
    p=h['p'][i].clip(TOL,1.)
    y=h['y']
    perm=np.random.default_rng(SEED).permutation(y)
    return dict(p=p,y=y[i],shuffle=perm[i],w=w,x=contrast_[:len(i)],now=contrast_[len(i):],
             raw=raw_[:len(i)],unconditional=raw_[len(i):],season=expected[len(i):])


def logistic(x,p,y,w):
    """Constrain all effects to be incremental log-odds, with exactly zero change at the typical answer."""
    k=p.shape[-1]
    logp=np.log(p.clip(TOL,1.))
    target=np.eye(k)[y]
    def objective(b):
        terms=log_softmax(logp+x@b.reshape(-1,k),axis=-1)
        loss=-np.sum(w[:,None]*target*terms)+.5*RIDGE*np.dot(b,b)
        error=(np.exp(terms)-target)*w[:,None]
        return loss,(x.T@error).ravel()+RIDGE*b
    r=minimize(objective,np.zeros(x.shape[-1]*k),jac=True,method='L-BFGS-B',options={'maxiter':128,'ftol':1.e-10})
    assert r.success and np.isfinite(r.x).all()
    return r.x.reshape(-1,k)


def diagnostic(models,local,method='x',label='y',future='now'):
    if not models:return np.zeros((len(local[future]),local['p'].shape[-1]))
    x,p,y,w=(np.concatenate([z[k]for z in models])for k in (method,'p',label,'w'))
    scale=np.sqrt(np.average((x*x).sum(-1),weights=w))
    if scale<TOL or len(np.unique(y))<2:return np.zeros((len(local[future]),p.shape[-1]))
    beta=logistic(x/scale,p,y,w)
    delta=local[future]@beta/scale
    return delta/np.maximum(1.,np.max(np.abs(delta),axis=-1,keepdims=True)/CAP)


def agree(a,b):
    # Pairwise evidence is credited only where local and leave-environment-out forecasts agree.
    ok=(a*b)>0.
    share=np.where(ok,np.sign(a)*np.sqrt(np.abs(a*b)),0.)
    return share-share.mean(-1,keepdims=True)


def compute(t,s):
    z,d,groups=present(t,s)
    cutoff=int(z['times'].min())
    collection={q:settled(q,s,cutoff)for q in peers(t)}
    valid={k:v for k,v in collection.items()if v is not None}
    assert t in valid
    output={v:np.zeros((len(d['i']),z['p'].shape[-1]))for v in VERSION}
    names=['']*len(d['i'])
    stats=[]
    support={q:dict(n=len(x['ids']),end=int(x['end']),id=digest(x['ids']))for q,x in valid.items()}
    for g,items in sorted(groups.items()):
        for j,i,_ in items:names[j]=g
        use={q:h for q,h in valid.items()if len({j for j,_ in h['entries'].get(g,())})>=MIN}
        if t not in use:continue
        cols=sorted({k for j,r in use[t]['entries'][g]for k in r})
        if not cols:continue
        ix=np.array([j for j,_,_ in items])
        live=adjust(z)[[i for _,i,_ in items]]
        local=profile(use[t],g,cols,live,[v for _,_,v in items])
        extra=[profile(h,g,cols)for q,h in use.items()if q!=t]
        all_=[local,*extra]
        local_=diagnostic([local],local)
        foreign=diagnostic(extra,local)
        pooled=diagnostic(all_,local)if extra else local_
        concordant=agree(local_,foreign)if extra else local_
        blend=.5*(pooled+local_)if extra else local_
        v=dict(domestic=local_,peers=foreign,common=pooled,balanced=blend,concordant=concordant,
               random=diagnostic(all_,local,label='shuffle'),year=diagnostic(all_,local,future='season'),
               raw=diagnostic(all_,local,method='raw',future='unconditional'))
        for name,delta in v.items():output[name][ix]=delta
        stats.append(dict(task=t,stage=s,kind=g,readings=len(ix),fields=len(cols),environments=len(use),
                 support=round(sum(x['w'].sum()for x in all_)),scale=float(np.sqrt((pooled**2).mean()))))
    return dict(ids=z['ids'],body=d['body'],i=d['i'],family=np.asarray(names),**output),stats,support


def stamp(s):return BASE/s/'complete.json'


def recipe(s):
    return dict(input=sha(receipt(s)),training=[sha(raw(k))for k in previous(s)],
               sources=[sha(Path(m.__file__))for m in (value_response,value_tracks)],
               reader=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),penalty=RIDGE,bound=CAP,variants=list(VERSION))


def run(s):
    mark=stamp(s);cfg=recipe(s)
    if mark.exists():
        assert read(mark)['spec']==cfg
        return
    tic=monotonic();files={};summary=[]
    assert not (OUT/'frozen.json').exists()
    for t in TASKS:
        f=mark.parent/(t+'.json');file=f.with_suffix('.npz')
        if not f.exists():
            pack,stats,support=compute(t,s)
            publish(f,dict(spec=cfg,data=store(file,pack),summary=stats,support=support,utc=utc()))
        info=read(f)
        assert cfg==info['spec']and sha(file)==info['data']
        files[t]=sha(f);summary+=info['summary']
        print(utc(),s,t,len(info['summary']),round(monotonic()-tic,1))
    publish(mark,dict(spec=cfg,tasks=files,rows=table(mark.parent/'profile.csv',summary),
                    seconds=monotonic()-tic,utc=utc()))


@lru_cache(21)
def effects(t,s):
    mark=stamp(s);f=mark.parent/(t+'.json');file=f.with_suffix('.npz')
    r=read(mark)
    assert r['spec']==recipe(s) and r['tasks'][t]==sha(f)and read(f)['data']==sha(file)
    with np.load(file,allow_pickle=False)as q:out=dict(q)
    z,a,defs,d=load(t,s)
    np.testing.assert_array_equal(out['ids'],z['ids'])
    for k in ('body','i'):np.testing.assert_array_equal(out[k],d[k])
    return z,a,defs,d,out


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    for s in p.parse_args().stages:run(s)
