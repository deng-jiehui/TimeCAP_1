"""Estimate claim-specific likelihoods from literal phrases on matched historical forecasts."""
from value_literalindex import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,save_npz,data,stats,vote,training,
       signature,history,limit,controls,state,posterior,previous,ROOT,PRIVATE,LABEL,H,WIDTH,marker,
       normalized,open_archive,closing,re,frequency,CONTRACT,current,fixed,eligible,details,
       INDEX,PATTERN,BLIND,FRESHNESS,visible,elapsed,evidence,HOME,DEST,TREATMENTS,EVENTS,K,MAX_WORDS,
       LOOP,cases,pair,parse,written,AUTO,ALL,VIEWS,BITS,COUNT,marker_,material)
from value_skills import BOUND
from value_revelation import reach
from value_prospect import moved,role
from value_foilworth import fast
from value_check import brier
from value_backcast import delivery
from value_trials import strict,freeze,absent,review_calibration,pick,result,mark as snapshot
from value_hearing import pair_delta
import value_leads,value_literalindex,value_foilworth,value_prospect

METHODS=('counter','actual','raw','presence','intensity','inverted','title','recent','same_title')
BASE='counter'
ROOT_=HOME/'readers'
DEPLOY=LOOP[1:]
RIDGE=2.
MIN=4
EPS=1.e-9


def conditional(h,values,selected,a,b):
    p=h['p'];y=h['y'];n=len(y)
    assert n==len(values)and len(y)==len(selected)
    mask=((y==a)|(y==b))&selected
    x=values.astype(float)
    pressure=p[:,b]/(p[:,a]+p[:,b]).clip(EPS)
    observed=(y==b).astype(float)
    # This is a score fit at the unchanged prior, with nuisance adjustment for season and prior odds.
    # Unsupported columns and unopposed targets receive no estimated correction.
    total=x[mask].sum(0)
    ok=(total>=MIN)&(mask.sum()-total>=MIN)&(len(np.unique(y[mask]))==2)
    signal=(observed-pressure)*mask
    scale=(pressure*(1.-pressure))*mask
    context=h['context']
    design=context[mask]
    penalty=np.diag([EPS]+[1.]*(design.shape[1]-1))
    pred=np.linalg.solve(design.T@design+penalty,design.T@x[mask])
    r=x-context@pred
    slope=r.T@signal/((r*r).T@scale+RIDGE)
    plain=x.T@signal/((x*x).T@scale+RIDGE)
    return np.where(ok,slope,0.),np.where(ok,plain,0.),total


def encoding(bits):
    # One returned passage. A repeated word inside an article is not another independent observation.
    return (bits[...,None]&BITS)>0


def lift(x,beta):
    return (x*beta).sum(-1)/np.sqrt(np.maximum(1,x.sum(-1)))


def instrument(h,old,new,items):
    m=len(items);n=len(new['row_count']);out=np.zeros((len(METHODS),n,m));coeff=[]
    for j,opt in enumerate(items):
        a=opt['first'];b=opt['second'];u=old['bits'][:,:,j];v=new['bits'][:,:,j]
        x=encoding(u[0]);q=encoding(v[0])
        raw=np.column_stack((x,x.any(1))).astype(float)
        r,p,s=conditional(h,raw,old['row_count']>0,a,b)
        coeff.append(dict(j=j,word=r[:K].tolist(),plain=p[:K].tolist(),n=s[:K].tolist(),
                     presence=float(r[K])))
        pos=np.maximum(0.,r[:K])
        out[0,:,j]=lift(q,pos)
        out[1,:,j]=lift(q,r[:K])
        out[2,:,j]=lift(q,np.maximum(0.,p[:K]))
        out[3,:,j]=q.any(1)*max(0.,r[K])
        out[4,:,j]=lift(q,np.maximum(0.,r[:K]))*np.sqrt(q.sum(1))
        out[5,:,j]=lift(q,np.minimum(0.,r[:K]))
        out[6,:,j]=lift(encoding(v[VIEWS.index('heading')]),pos)
        out[7,:,j]=lift(encoding(v[VIEWS.index('recent')]),pos)
        out[8,:,j]=lift(encoding(new['heading'][:,j]),pos)
    assert np.isfinite(out).all()
    return out.clip(-BOUND,BOUND),coeff


def select(mode):
    return VIEWS.index({'title':'heading','recent':'recent'}.get(mode,'rank'))


def compute(t,s,name):
    h,z=history(t,s);a=h['ix'];b=z['ix']
    past,items=material(t,a,name);present,other=material(t,b,name)
    assert items==other and max(h['end'])<min(z['times'])
    values,coeff=instrument(h,past,present,items)
    for i,m in enumerate(METHODS):
        assert not np.any(values[i][present['idx'][select(m)]<0])
    return dict(ids=z['ids'],ix=b,values=values,**present),dict(task=t,stage=s,earlier=len(a),n=len(b),
           before=digest(h['ids'].tolist()),last=int(max(h['end'])),cut=int(min(z['times'])),menu=items,stats=coeff)


def mark(name,s):return ROOT_/name/s/'complete.json'


def cfg(name,s):
    from value_last import receipt
    return dict(program=sha(Path(__file__)),stage=s,hits=sha(marker_(name)),
        prior=[sha(receipt(a))for a in LOOP[:LOOP.index(s)+1]],strategies=list(METHODS),
        minimum=MIN,penalty=RIDGE,bound=BOUND,seed=SEED,seeds=list(SEEDS),name=name,
        helpers=[sha(Path(m.__file__))for m in (value_leads,value_literalindex,value_foilworth,value_prospect)])


def build(name,s):
    tic=monotonic();f=mark(name,s);params=cfg(name,s)
    if f.exists():
        for t in TASKS:load(t,s,name)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        q=f.parent/(t+'.json');p=q.with_suffix('.npz')
        if not q.is_file():
            start=monotonic();d,m=compute(t,s,name)
            if not p.is_file():save_npz(p,**d)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in d.items():np.testing.assert_array_equal(v,src[k])
            publish(q,dict(cfg=params,hash=sha(p),report=m,seconds=monotonic()-start,utc=utc()))
        meta=read(q);assert meta['cfg']==params and meta['hash']==sha(p)
        files[t]=sha(q)
    publish(f,dict(cfg=params,files=files,seconds=monotonic()-tic,utc=utc()))
    print(utc(),name,s,round(monotonic()-tic,2))


@lru_cache(48)
def load(t,s,name=LABEL):
    f=mark(name,s);q=f.parent/(t+'.json');p=q.with_suffix('.npz');r=read(f);m=read(q)
    assert r['cfg']==m['cfg']==cfg(name,s)and sha(p)==m['hash']and r['files'][t]==sha(q)
    z=state(t,s);info=m['report']
    assert info['last']<info['cut']==z['times'].min()
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    for k in ('ix','ids'):np.testing.assert_array_equal(z[k],d[k])
    a,b=current(z)
    l=np.array([r['first']for r in info['menu']]);u=np.array([r['second']for r in info['menu']])
    ok=(a[:,None]==l[None])&(b[:,None]==u[None])
    return z,dict(**d,first=a,second=b,eligible=ok,allowed=reach(z),menu=info['menu'],coeff=info['stats'])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',nargs='+',choices=LOOP)
    for s in p.parse_args().stage:build(LABEL,s)
