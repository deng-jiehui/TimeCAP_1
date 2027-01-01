"""Fit a query-blind revision reader using only observations that settled before the next batch."""
from value_releasedpairs import (SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,
   ArgumentParser,table,utc,monotonic,lru_cache,Counter,defaultdict,save_npz,book,EARLY,TRAIN,CLOSE,
   PHASES,FITSTAGES,informative,words,state,OBSERVED,clean,OUT,DAY,claims,voice,judgement,query,
   signature,normalize,indices,ENOUGH,MAXIMUM,TOL,EPSILON,REGULARIZATION,UNIT,PENALTY,PRIOR,PRIMARY,
   CLOUD,ROUTES,base,metadata,HOME,TEXT,MEASURE,NOW,DELAYED,DELAYS,catalog,names,batch)
from value_articlecontrast import start,returns,centered
from value_searchrevision import past
from value_check import metrics
from scipy.linalg import solve
import value_articlecontrast,value_releasedpairs,value_searchrevision

OUTPUT=HOME/'impact'
FRESH='new'
STALE='old'
EDIT='edit'
CLOCK='clock'
TOGETHER='joint'
NARROW='interval'
UNION='linked'
READERS=(FRESH,STALE,EDIT,CLOCK,TOGETHER,NARROW,UNION)
CANDIDATES=(FRESH,EDIT,UNION)
PREDICTORS=READERS[:5]
TIME_FIELDS=('age','start','stop','time','old')
FORWARD=('ix','slots','pos','ptr','ids','clocks','ends','changed','group','style','p',*TIME_FIELDS)


@lru_cache(28)
def library(t,s,design):return batch(t,s,design)


def periods(s):return (EARLY,)if s==EARLY else FITSTAGES


def compose(a):
    assert 'p'in a
    p=a['p'][a['pos']]
    transition=a['obs'][:,1]-a['obs'][:,0]
    age=np.log1p(a['age'])
    elapsed=np.log1p((a['time']-a['old'])/DAY)
    assert np.all(a['age']>0) and np.all(elapsed>0)
    length=a['stop']-a['start']
    c=np.column_stack([np.ones(len(p)),p,p**2,length,a['start']])
    return dict(c=c,clock=np.column_stack([age,elapsed]),curr=a['obs'][:,1],prev=a['obs'][:,0],
       shift=transition,p=p,group=a['group'],allowed=a['changed'],length=length)


def sketch(d,view):
    q=d['c'];mask=np.ones(len(q),bool)
    if view==CLOCK:return q,d['clock'],mask
    q=np.column_stack([q,d['clock']])
    if view==FRESH:x=d['curr']
    elif view==STALE:x=d['prev']
    elif view==EDIT:
        q=np.column_stack([q,d['prev']]);x=d['shift']
        mask=d['allowed']&(np.linalg.norm(x,axis=1)>TOL)
    elif view==TOGETHER:x=np.column_stack([d['curr'],d['shift']])
    else:raise KeyError(view)
    return q,x,mask


def historical(t,s,design):
    parts=[];ends=[];date=[];y=[];local=[];count=0
    for stage in periods(s):
        v=library(t,stage,design)
        parts.append(compose(v));ends.extend(v['ends'][v['pos']])
        date.extend(count+v['pos']);count+=len(v['ix'])
        y.extend(v['y'][v['pos']]);local.extend(v['local'])
    h={k:np.concatenate([d[k]for d in parts])for k in parts[0]}
    h.update(ends=np.array(ends,int),date=np.array(date,int),truth=np.array(y,int),local=np.array(local,int))
    assert (h['truth']>=0).all()and np.all((h['local']==h['truth'])|(h['local']<=h['truth']))
    return h


def timeblocks(a,s):
    # Never split a shared cutoff across different blocks.
    cut=a['clocks'];n=len(cut);i=start(n)if s==EARLY else 0
    if s in PHASES:
        yield np.arange(n);return
    while i<n:
        end=min(i+UNIT,n)
        while end<n and cut[end]==cut[end-1]:end+=1
        yield np.arange(i,end)
        i=end


def balanced(date):
    keys,i,n=np.unique(date,return_inverse=True,return_counts=True)
    return 1./n[i],len(keys)


def regression(c,x,weights):
    penalty=REGULARIZATION*np.diag(np.r_[0.,np.ones(c.shape[1]-1)])
    cx=c.T*weights
    return solve(cx@c+penalty,cx@x,assume_a='pos')


def fit(c,x,p,y,dates):
    weights,n=balanced(dates)
    if n<ENOUGH:return None
    assert (y>=0).all()and len(y)==len(x)==len(p)==len(dates)
    proj=regression(c,x,weights)
    v=x-c@proj
    scale=np.sqrt(weights@(v*v).sum(1)/n)
    if not np.isfinite(scale)or scale<TOL:return None
    v/=scale
    target=np.eye(p.shape[1])[y]
    # Nuisance terms contain the original probability and the covered part of the horizon.
    # Regress a residual, so a constant observation cannot move a forecast.
    error=target-p
    error-=c@regression(c,error,weights)
    curvature=(1.-np.square(p).sum(1))/(p.shape[1]-1)
    info=(v.T*(weights*curvature))@v
    coeff=solve(info+PENALTY*np.eye(x.shape[1]),(v.T*weights)@error,assume_a='pos')/scale
    coeff-=coeff.mean(1,keepdims=True)
    return proj,coeff


def response(model,c,x,k):
    if model is None:return np.zeros((len(c),k))
    z=(x-c@model[0])@model[1]
    assert np.all(np.isfinite(z))
    return z/np.maximum(1.,np.max(abs(z),axis=-1,keepdims=True)/MAXIMUM)


def agree(a,b):
    # Restrict the whole-window effect by its agreement with the same case's local risk signal.
    # Negative or zero projection means that a revision cannot justify the global change.
    length=(a*a).sum(1)
    same=np.divide((a*b).sum(1),length,out=np.zeros_like(length),where=length>TOL*TOL)
    return a*np.clip(same,0.,1.)[:,None]


def ledger(t,s,design):
    a=library(t,s,design)
    packet={k:a[k]for k in FORWARD}
    n=len(a['pos']);k=a['p'].shape[-1]
    packet.update({v:np.zeros((n,k))for v in READERS})
    packet.update(history=np.full(len(a['ix']),-1,np.int64),served=np.zeros(len(a['ix']),bool))
    if t not in informative():return packet
    h=historical(t,s,design);d=compose(a)
    for block in timeblocks(a,s):
        cut=int(min(a['clocks'][block]));before=h['ends']<cut
        packet['served'][block]=True
        if before.any():packet['history'][block]=max(h['ends'][before])
        current=np.isin(a['pos'],block)
        for group in sorted(set(a['group'][current])):
            earlier=before&(h['group']==group);now=current&(d['group']==group)
            if not earlier.any():continue
            for name in PREDICTORS:
                c,x,mask=sketch(h,name);q,z,ok=sketch(d,name)
                tested=now&ok
                if not tested.any():continue
                def read_(target):
                    keep=earlier&mask&(h[target]>=0)
                    m=fit(c[keep],x[keep],h['p'][keep],h[target][keep],h['date'][keep])
                    return response(m,q[tested],z[tested],k)
                packet[name][tested]=read_('truth')
                if name==EDIT:packet[NARROW][tested]=read_('local')
    packet[UNION]=agree(packet[EDIT],packet[NARROW])
    assert np.all(packet['history']<a['clocks'])
    for view in READERS:
        assert not packet[view][~packet['served'][a['pos']]].any()
        if view in (EDIT,NARROW,UNION):assert not packet[view][~a['changed']].any()
        assert np.isfinite(packet[view]).all() and (np.abs(packet[view])<=MAXIMUM+1.e-10).all()
    return packet


def audit(t,s,design,r):
    if s not in FITSTAGES or t not in informative():return []
    a=library(t,s,design);z=state(t,s)
    rows=[]
    for channel in sorted(set(a['group'])):
        use=a['group']==channel
        for view in READERS:
            v=np.flatnonzero(use&r['served'][a['pos']])
            if not len(v):continue
            dates=a['pos'][v]
            ix=a['ix'][dates]
            g,n=returns(z,ix,r[view][v],a['y'][dates])
            w,count=balanced(dates)
            rows.append(dict(task=t,phase=s,mode=design,group=str(channel),reader=view,dates=count,
                   offers=len(v),valid=int(a['changed'][v].sum()),moved=int((r[view][v]!=0).any(1).sum()),
                   brier=float(w@g),net=float(w@n),cost=2*len(v)))
    return rows


def stamp(s,design):return OUTPUT/design/s/'complete.json'


def settings(s,design):
    stages=list(dict.fromkeys((*periods(s),s)))
    return dict(program=sha(Path(__file__)),design=design,seed=SEED,seeds=list(SEEDS),scope=s,
          offers=[sha(names(k))for k in stages],inputs=[sha(judgement(k))for k in stages],
          unit=UNIT,regularization=REGULARIZATION,penalty=PENALTY,min_dates=ENOUGH,cap=MAXIMUM,
          policies=list(READERS),code=[sha(Path(m.__file__))for m in
               (value_releasedpairs,value_articlecontrast,value_searchrevision)])


@lru_cache(32)
def sealed(t,s,design=NOW):
    f=stamp(s,design);flag=f.parent/(t+'.json');r=flag.with_suffix('.npz')
    x=read(f)
    assert x['spec']==settings(s,design)and sha(flag)==x['files'][t]
    rec=read(flag);assert rec['spec']==x['spec'] and rec['hash']==sha(r)
    with np.load(r,allow_pickle=False)as d:return dict(d)


def run(s,design):
    tic=monotonic();cfg=settings(s,design);f=stamp(s,design)
    if f.exists():assert read(f)['spec']==cfg;return
    rows=[];files={}
    for t in TASKS:
        p=f.parent/(t+'.json');dest=p.with_suffix('.npz')
        if not p.exists():
            d=ledger(t,s,design);log=audit(t,s,design,d)
            if not dest.is_file():save_npz(dest,**d)
            else:
                with np.load(dest,allow_pickle=False)as a:
                    for k,v in d.items():np.testing.assert_array_equal(a[k],v)
            publish(p,dict(spec=cfg,hash=sha(dest),rows=log))
        rec=read(p)
        assert rec['spec']==cfg and rec['hash']==sha(dest)
        files[t]=sha(p);rows+=rec['rows']
        print(utc(),t,s,design,len(rec['rows']),round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,files=files,report=table(f.with_suffix('.csv'),rows)if rows else None,
        utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=OBSERVED);p.add_argument('design',choices=list(DELAYS))
    a=p.parse_args();run(a.phase,a.design)
