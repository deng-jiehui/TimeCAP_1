"""Training-only observation bottleneck. A released bulletin predicts the unexpected part of an event."""
from value_backseek import (STUDY,SEED,SEEDS,SETUP,TASKS,OUT,CACHE,Path,read,sha,publish,table,np,
    ArgumentParser,monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,FIELDS,ACTUAL,
    menu,settle,limit,SIGN,SURFACE,TAPE,WEEKLY,SPEC,history,request,write,REVISION,verify,clean,w,SYSTEM,LIMIT,
    labels,fixed,relation,MARK,reports,evaluate,decode,normal,center,STYLES,INTENT,MIN,inventory,title,
    full_cfg,PREFIX,SCHEMAS,ground,MATCH)
from value_revise import reply,assay
from value_anticipate import measurements,controls,state,save_npz,slope,adjust,posterior,training,stats
from value_prospect import moved,summary
from value_assimilate import previous
from value_rehearse import current,role
from value_check import brier
from value_data import vote
from hashlib import sha256
import warnings,value_revise,value_assimilate,value_skills,value_anticipate,value_backseek

AREA=STUDY/'read'
STAGES=('fit','cal','review')
METHODS=('via','linear','noise','direct')
REPRESENT=('reported','windows')
RIDGE=8.
EPS=1.e-10


def basis(c,a,x,u):
    z,valid=normal(x,u)
    z=center(z,c,a,valid)
    covered=valid.any(1)
    active=covered[:len(c)]
    if not active.any():return np.zeros_like(z),np.zeros(len(z),bool)
    scale=np.sqrt(np.mean(np.sum(z[:len(c)][active]**2,axis=1)))
    if scale<EPS:return np.zeros_like(z),np.zeros(len(z),bool)
    return z/scale,covered


def observation(h,raw):
    ctx=h['context']
    return basis(ctx,ctx[:0],raw,raw[:0])


def prior(h,x,present,noise=False):
    n=len(x)
    good=present.copy()
    if noise:
        # Scramble only within the valid historical set, preserving publication and set size.
        x=x.copy()
        x[good]=np.random.default_rng(SEED).permutation(x[good],axis=0)
    k=h['p'].shape[1];p=h['p'][good];y=h['y'][good]
    valid=len(y)>=MIN and len(np.unique(y))==k
    linear=np.zeros((x.shape[1],k))
    coef=np.zeros_like(linear)
    if valid:
        r=x[good]
        coef=slope(r,y,p,np.ones(len(y)),RIDGE)
        linear=np.linalg.solve(r.T@r+RIDGE*np.eye(x.shape[1]),r.T@(np.eye(k)[y]-p))
    return dict(w=x,valid=good,logit=coef,prob=linear,ok=valid)


def project(x,w,reg=RIDGE):
    return np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@w)


def transport(x,present,model,n):
    # No observation from the prediction period is accepted in this function.
    assert len(model['w'])==n and x.shape[0]>n
    good=present[:n]&model['valid']
    k=model['logit'].shape[1]
    empty=np.zeros((len(x)-n,k));hyp=np.zeros((len(x)-n,model['w'].shape[1]))
    if good.sum()<MIN or not model['ok']:return empty,empty,hyp
    beta=project(x[:n][good],model['w'][good])
    est=x[n:]@beta
    assert not np.any(est[~present[n:]])
    return adjust(est@model['logit']),est@model['prob'],est


def directly(h,x,mask):
    n=len(h['ix'])
    rows=mask[:n]
    k=h['p'].shape[1]
    if rows.sum()<MIN or len(np.unique(h['y'][rows]))<k:return np.zeros((len(x)-n,k))
    beta=slope(x[:n][rows],h['y'][rows],h['p'][rows],np.ones(rows.sum()),RIDGE)
    return adjust(x[n:]@beta)


def units(q):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.column_stack([f(q,axis=1)for f in (np.nanmean,np.nanmin,np.nanmax)])


def statements(t,h,cut):
    values=list(settle(t,h['ix'],cut))
    for rec in inventory()[t]['rows']:
        if rec['status']!='ok':continue
        mode=rec['mode'];focus=rec['focus']
        status,i,key,witness=assay(values,reply(t,focus,mode))
        assert i==rec['index']and key==rec['expression']and status in ('ok','unsupported')
        if witness is None:witness=np.full(len(h['ix']),np.nan)
        yield mode+'/'+focus,witness[:,None]
    grouped=defaultdict(list)
    for j,(key,q,available)in enumerate(values):
        # Same question-free dictionary for all observation types.
        x=units(q)
        yield 'entry/'+str(j),x
        grouped[key[0]].append(x)
    yield 'all',np.column_stack([x for group in grouped.values()for x in group])


def claims(t,h,cut):
    items={}
    index={}
    lookup={}
    names=[]
    for key,x in statements(t,h,cut):
        w,valid=observation(h,x)
        tag=sha256(np.ascontiguousarray(w).tobytes()+valid.tobytes()).hexdigest()
        if tag not in lookup:
            lookup[tag]=len(items)
            items[len(items)]=(prior(h,w,valid),prior(h,w,valid,True))
            names.append(key)
        index[key]=lookup[tag]
    return items,index,names


def available(t,h,z,key,view):
    report=reports(t,'from_now')[key]
    pos=np.r_[h['ix'],z['ix']]
    clock=np.r_[h['times'],z['times']]
    receipt=report['time'][pos]
    assert np.all(receipt<clock)
    X=measurements(key,report,view)
    x,ready=basis(h['context'],controls(z),X[h['ix']],X[z['ix']])
    seen=receipt>0
    assert not np.any(ready&~seen)
    return x,ready,seen[len(h['ix']):],receipt[len(h['ix']):]


def compute(t,s):
    h,z=history(t,s);n=len(h['ix'])
    cut=int(min(z['times']))
    assert cut==limit(t,s)and max(h['end'])<cut
    models,lookup,names=claims(t,h,cut)
    width=len(z['ix']);k=h['p'].shape[-1]
    m=len(labels(t))
    dim=(len(REPRESENT),m,width)
    receipt=np.zeros((m,width),np.int64)
    ready=np.zeros(dim,bool)
    direct=np.zeros((*dim,k))
    effects=np.zeros((len(METHODS)-1,len(models),*dim,k))
    values=np.zeros((len(models),*dim))
    for vi,view in enumerate(REPRESENT):
        for j,key in enumerate(labels(t)):
            x,obs,seen,times=available(t,h,z,key,view)
            receipt[j]=times
            ready[vi,j]=obs[n:]
            direct[vi,j]=directly(h,x,obs)
            for i,(actual,shuffled)in models.items():
                via,linear,est=transport(x,obs,actual,n)
                noise=transport(x,obs,shuffled,n)[0]
                effects[:,i,vi,j]=np.stack((via,linear,noise))
                if est.shape[1]==1:values[i,vi,j]=est.ravel()
    info=dict(n=n,end=int(max(h['end'])),start=cut,ids=digest(h['ids'].tolist()),lookup=lookup,
              names=names,views=list(REPRESENT),methods=list(METHODS))
    output=dict(ids=z['ids'],ix=z['ix'],receipt=receipt,ready=ready,labels=np.array(labels(t)),
                direct=direct,effects=effects,values=values)
    for k in ('direct','effects','values'):assert np.isfinite(output[k]).all()
    return info,output


def mark(s):return AREA/s/'complete.json'


def params(s):
    return dict(code=sha(Path(__file__)),references=[sha(Path(m.__file__))for m in
            (value_assimilate,value_skills,value_revise,value_anticipate,value_backseek)],
            public=sha(MARK),settled=sha(SIGN),plans=sha(PREFIX),requests=sha(MATCH),seed=SEED,seeds=list(SEEDS),
            role=s,l2=RIDGE,minimum=MIN,views=list(REPRESENT),methods=list(METHODS))


def build(s):
    start=monotonic();cfg=params(s)
    complete=mark(s)
    if complete.exists():
        for t in TASKS:load(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        file=complete.parent/(t+'.npz');meta=file.with_suffix('.json')
        if not meta.exists():
            tic=monotonic()
            info,arrays=compute(t,s)
            if file.is_file():
                with np.load(file,allow_pickle=False)as old:
                    for k,v in arrays.items():np.testing.assert_array_equal(old[k],v)
            else:save_npz(file,**arrays)
            publish(meta,dict(spec=cfg,checksum=sha(file),info=info,utc=utc(),seconds=monotonic()-tic))
        d=read(meta)
        assert d['checksum']==sha(file)and d['spec']==cfg
        files[t]=sha(meta)
        print(utc(),s,t,len(d['info']['names']),round(monotonic()-start,2))
    publish(complete,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-start))


@lru_cache(21)
def load(t,s):
    z=state(t,s);q=mark(s)
    f=q.parent/(t+'.json')
    done=read(q);meta=read(f);path=f.with_suffix('.npz')
    assert meta['spec']==done['spec']==params(s)and done['files'][t]==sha(f)and meta['checksum']==sha(path)
    with np.load(path,allow_pickle=False)as g:d=dict(g)
    for k in ('ids','ix'):np.testing.assert_array_equal(z[k],d[k])
    np.testing.assert_array_equal(labels(t),d['labels'])
    assert meta['info']['end']<limit(t,s)and np.all(d['receipt']<z['times'])
    return z,d|meta['info']


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',nargs='+',choices=STAGES)
    for s in cli.parse_args().stage:build(s)
