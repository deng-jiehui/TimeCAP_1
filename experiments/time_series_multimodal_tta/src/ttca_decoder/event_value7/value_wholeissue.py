"""Return one complete change record with all coincident periods, irrespective of archive chunking."""
from value_pairpulse import (SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,ArgumentParser,table,
    utc,monotonic,lru_cache,Counter,defaultdict,save_npz,EARLY,TRAIN,CLOSE,PHASES,FITSTAGES,informative,
    state,OBSERVED,clean,DAY,query,signature,normalize,indices,ENOUGH,MAXIMUM,TOL,EPSILON,REGULARIZATION,
    UNIT,PENALTY,PRIOR,PRIMARY,CLOUD,ROUTES,base,metadata,HOME,TEXT,MEASURE,NOW,DELAYED,DELAYS,catalog,
    FRESH,EDIT,UNION,CLOCK,STALE,TOGETHER,NARROW,CANDIDATES,READERS,OUTPUT,library,stamp,sealed,
    returns,centered,past,balanced,fit,response,timeblocks)
from value_sgxsession import PRODUCT,HEADING,SUMMARY as EXCHANGE,snapshot
from value_releasedpairs import names
from value_articlecontrast import start
from value_check import metrics,vote
from value_presspolicy import correct,passage
from value_backcast import moved
import value_sgxsource,value_sgxsession,value_pairpulse,value_releasedpairs

ROOT=HOME/'publications'
SETTLE='settlement'
CURRENT='current'
CHANGE='revision'
FIELDS=(CURRENT,CHANGE,CLOCK)
ALLOWED=(CURRENT,CHANGE)


def full_record(a,docs,j,where):
    sample=docs[a['slots'][where[0]]]
    idx=np.asarray(where,int)
    order=np.argsort(a['start'][idx],kind='stable');idx=idx[order]
    lo,hi=a['start'][idx],a['stop'][idx]
    assert (lo>=0.).all()and (hi<=1.).all()and np.all(lo<hi)
    assert (lo[1:]>=hi[:-1]).all()
    assert np.all(a['pos'][idx]==j)
    for k in ('group','style','time','old'):assert np.unique(a[k][idx]).size==1
    x=a['obs'][idx]
    if sample['style']==TEXT:
        # Class-wise strongest evidence and duration-weighted mean. Splitting an unchanged span has no effect.
        cover=(hi-lo).sum()
        v=np.column_stack([np.max(x,axis=0),np.average(x,axis=0,weights=hi-lo)])
    else:
        assert len(idx)==1
        cover=1.;v=x[0,:,:2]
    return dict(date=int(j),issuer=sample['issuer'],source=sample['source'],kind=sample['style'],
           clock=int(sample['time']),old=int(sample['old']),changed=bool(a['changed'][idx].any()),
           pieces=a['slots'][idx].tolist(),span=float(cover),start=float(lo[0]),end=float(hi[-1]),
           obs=v,heading=sample['heading'])


def exchange_record(pair,j):
    x=np.array([[np.log(u['settle'])]for u in (pair['left'],pair['right'])])
    return dict(date=int(j),issuer=PRODUCT,source=HEADING,kind=SETTLE,clock=int(pair['time']),
          old=int(pair['old']),changed=bool(x[0,0]!=x[1,0]),pieces=[],span=1.,start=0.,end=1.,
          obs=x,heading=HEADING,contract=pair['contract'],first=pair['first'],last=pair['last'])


@lru_cache(32)
def book(t,s,design=NOW):
    if t not in informative():return []
    a=library(t,s,design);docs=catalog(t,s,design)
    z=state(t,s);result=[];batch=defaultdict(list)
    for i,k in enumerate(a['slots']):
        q=docs[k]
        batch[(int(a['pos'][i]),q['source'],q['issuer'],q['time'],q['old'])].append(i)
    for key,slots in batch.items():
        record=full_record(a,docs,key[0],slots)
        result.append(record)
    for j,p in enumerate(np.asarray(snapshot(t,s,DELAYS[design]),dtype=object)[a['ix']]):
        if p:result.append(exchange_record(p,j))
    for r in result:
        assert 0<r['span']<=1.+1.e-9 and r['old']<r['clock']<a['clocks'][r['date']]
    return sorted(result,key=lambda q:(q['date'],-q['clock'],q['issuer'],q['source']))


def address(issue):return (issue['kind'],issue['source'],issue['issuer'])


def frame(t,s,design=NOW):
    a=library(t,s,design);items=book(t,s,design)
    n=len(a['ix'])
    pos=np.array([u['date']for u in items],int)
    ptr=np.r_[0,np.bincount(pos,minlength=n).cumsum()]
    mx=max([2*len(SPEC[t]['classes'])]+[i['obs'].shape[1]for i in items])
    x=np.zeros((len(items),2,mx))
    for j,u in enumerate(items):x[j,:,:u['obs'].shape[1]]=u['obs']
    def raw(k,dtype=float):return np.array([u[k]for u in items],dtype)
    p=a['p'][pos];lead=(state(t,s)['start'][a['ix']]-a['clocks'])[pos]
    assert np.all(lead>=0)
    date=raw('clock',np.int64);old=raw('old',np.int64)
    c=np.column_stack([np.ones(len(p)),p,p*p,lead/DAY,raw('start'),raw('span'),raw('end')])
    times=np.column_stack([np.log1p((a['clocks'][pos]-date)/DAY),np.log1p((date-old)/DAY)])
    out=dict(c=c,p=p,clock=times,observed=x,valid=raw('changed',bool),when=date,earlier=old,
             group=raw('source',str),identity=np.asarray([digest(list(address(q)))for q in items],str),
             pos=pos,ptr=ptr,ends=a['ends'],clocks=a['clocks'],ix=a['ix'],ids=a['ids'])
    if t in informative() and s in FITSTAGES:out.update(y=a['y'])
    return out


def data_(r):
    p=r['pos']
    return dict(**{k:r[k]for k in ('c','p','clock','observed','valid','group','identity')},
                settled=r['ends'][p],dates=r['clocks'][p],y=r['y'][p])


def history(t,s,design):
    parts=[data_(frame(t,stage,design))for stage in ((EARLY,)if s==EARLY else FITSTAGES)]
    return {k:np.concatenate([a[k]for a in parts])for k in parts[0]}


def design_(d,v):
    x=d['observed'];q=d['c'];mask=np.ones(len(q),bool)
    if v==CLOCK:return q,d['clock'],mask
    q=np.column_stack([q,d['clock']])
    if v==CURRENT:return q,x[:,1],mask
    if v==CHANGE:
        diff=x[:,1]-x[:,0]
        return np.column_stack([q,x[:,0]]),diff,d['valid']&(np.linalg.norm(diff,axis=1)>TOL)
    raise KeyError(v)


def compute(t,s,design):
    r=frame(t,s,design)
    d={k:r[k]for k in ('pos','ptr','group','identity','valid','ix','clocks','ids','when','earlier')}
    d.update({k:np.zeros_like(r['p'])for k in FIELDS})
    d.update(served=np.zeros(len(r['ix']),bool),last=np.full(len(r['ix']),-1,int))
    if t not in informative():return d
    h=history(t,s,design)
    for view in FIELDS:
        c,x,ok=design_(h,view);q,z,allow=design_(r,view)
        for block in timeblocks(r,s):
            cutoff=min(r['clocks'][block]);ready=h['settled']<cutoff
            d['served'][block]=True
            if ready.any():d['last'][block]=max(h['settled'][ready])
            now=np.isin(d['pos'],block)&allow
            for name in np.unique(r['group'][now]):
                # A publisher's many supported intervals and stations get one training vote per case.
                earlier=ok&ready&(h['group']==name);current=now&(r['group']==name)
                m=fit(c[earlier],x[earlier],h['p'][earlier],h['y'][earlier],h['dates'][earlier])
                d[view][current]=response(m,q[current],z[current],r['p'].shape[1])
    assert not d[CHANGE][~r['valid']].any()and (d['last']<d['clocks']).all()
    assert all(np.isfinite(d[k]).all()and (np.abs(d[k])<=MAXIMUM+EPSILON).all()for k in FIELDS)
    return d


def diagnose(t,s,design,d):
    if s not in FITSTAGES or not len(d['pos']):return []
    a=library(t,s,design);z=state(t,s);ix=d['ix'][d['served']];truth=a['y'][d['served']]
    out=[];k=len(SPEC[t]['classes'])
    reference=metrics(z,truth,z['pred'][:,ix],z['p'][:,ix])
    for identity in sorted(set(d['identity'])):
        present=np.flatnonzero(d['identity']==identity)
        sample=book(t,s,design)[present[0]]
        pos=d['pos'][present]
        assert len(pos)==len(np.unique(pos))
        idx=np.full(len(a['ix']),-1,int);idx[pos]=present
        for view in FIELDS:
            step=passage(d[view],idx[d['served']])
            p=correct(z['p'][:,ix],step,np.ones(len(ix)))
            pred=(z['off'][:,ix]+z['slope'][:,ix]*p).argmax(-1)
            u=metrics(z,truth,pred,p);g,f=returns(z,ix,step,truth)
            yes=vote(pred,k)==truth;initial=vote(z['pred'][:,ix],k)==truth
            out.append(dict(task=t,phase=s,version=design,view=view,kind=sample['kind'],source=sample['source'],
               issuer=sample['issuer'],n=len(ix),hits=int(np.sum(idx[d['served']]>=0)),
               adjusted=int(np.any(p!=z['p'][:,ix],axis=(0,2)).sum()),gain=float(g.sum()),net=float(f.sum()),
               improved=int(np.sum(yes&~initial)),harmed=int(np.sum(initial&~yes)),
               f1=u['macro_f1'],delta_f1=u['macro_f1']-reference['macro_f1'],auroc=u['auroc'],
               delta_auroc=u['auroc']-reference['auroc']))
    return out


def path(s,design):return ROOT/design/s/'complete.json'


def settings(s,design):
    return dict(seed=SEED,seeds=list(SEEDS),mode=design,stage=s,code=sha(Path(__file__)),archive=sha(EXCHANGE),
               prior=[sha(stamp(k,design))for k in dict.fromkeys((*FITSTAGES,s))],
               views=list(FIELDS),step=UNIT,limit=MAXIMUM,penalty=PENALTY,min_days=ENOUGH,
               members=[sha(Path(m.__file__))for m in
                      (value_sgxsource,value_sgxsession,value_pairpulse,value_releasedpairs)])


@lru_cache(36)
def records(t,s,design=NOW):
    f=path(s,design);r=f.parent/(t+'.json');target=r.with_suffix('.npz')
    source=read(f);a=read(r)
    assert source['spec']==settings(s,design)==a['spec']and source['files'][t]==sha(r)
    assert a['archive']==sha(target)
    with np.load(target,allow_pickle=False)as u:return dict(u)


def run(s,design):
    tic=monotonic();cfg=settings(s,design);f=path(s,design)
    if f.exists():assert read(f)['spec']==cfg;return
    rows=[];files={}
    for t in TASKS:
        p=f.parent/(t+'.json');dest=p.with_suffix('.npz')
        if not p.exists():
            d=compute(t,s,design);diag=diagnose(t,s,design,d)
            if not dest.exists():save_npz(dest,**d)
            else:
                with np.load(dest,allow_pickle=False)as x:
                    for k,v in d.items():np.testing.assert_array_equal(v,x[k])
            publish(p,dict(spec=cfg,archive=sha(dest),report=diag))
        r=read(p)
        assert r['spec']==cfg and r['archive']==sha(dest)
        files[t]=sha(p);rows+=r['report']
        print(utc(),t,s,design,len(r['report']),round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,files=files,report=table(f.with_suffix('.csv'),rows)if rows else None,
            seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=OBSERVED);p.add_argument('version',choices=list(DELAYS))
    a=p.parse_args();run(a.phase,a.version)
