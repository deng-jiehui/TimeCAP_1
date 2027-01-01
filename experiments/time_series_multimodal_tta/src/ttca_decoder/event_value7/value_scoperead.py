"""Estimate incremental evidence relative to the prior probability of seeing the same words.

A miss cannot supply evidence. Even a returned passage that merely repeats the expected fact is weak.
"""
from value_quarry import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,save_npz,data,stats,vote,training,
       signature,history,limit,controls,state,posterior,previous,ROOT,PRIVATE,LABEL,H,WIDTH,marker,
       normalized,open_archive,closing,re,frequency,CONTRACT,current,fixed,eligible,details,
       INDEX,PATTERN,BLIND,FRESHNESS,visible,elapsed,evidence,HOME,DEST,TREATMENTS,EVENTS,K,MAX_WORDS,
       LOOP,cases,pair,parse,write,request,w,REVISION,SYSTEM,LIMIT,verify,TYPED,ROOT_,LEX,NOTE,MIX,
       DUTY,LITERAL,menu,local,VIEWS,COUNT,BITS,COLUMNS,marker_,material,TIGHT,UNRESTRICTED,RANGE)
from value_literalread import (encoding,select,conditional,lift,BOUND,reach,MIN,EPS,pair_delta,delivery,
          strict,freeze,absent,review_calibration,pick,result,snapshot)
from value_literalgain import split_credit
from value_proceeds import outcomes,KEYS,periods
import value_quarry,value_literalread,value_literalgain,value_proceeds

ROOM=ROOT_/'settlements'
ALPHA=2.
NUISANCE=1.
STYLES=('surprise','ordinary','unrestricted','concept','net','heading','title','recent','unedited',
        'joint','previous')
PRIMARY='surprise'
DEPLOY=LOOP[1:]


def innovation(h,z,earlier,later,a,b,valid):
    # Fit conditional on publications being available. Missing is neither a negative nor a zero claim.
    x=earlier.astype(float);q=later.astype(float)
    ok=(x[valid].sum(0)>=MIN)&((1.-x[valid]).sum(0)>=MIN)
    c=h['context'];test=controls(z)
    reg=np.diag([EPS]+[NUISANCE]*(c.shape[1]-1))
    projection=np.linalg.solve(c[valid].T@c[valid]+reg,c[valid].T@x[valid])
    residual=x-(c@projection).clip(0.,1.)
    fresh=(q-(test@projection).clip(0.,1.))*q
    mask=valid&np.isin(h['y'],(a,b))
    p=h['p'];p=p[:,b]/(p[:,a]+p[:,b]).clip(EPS)
    weight=mask*p*(1.-p)
    error=mask*((h['y']==b)-p)
    residual=residual*ok
    gram=residual.T@(residual*weight[:,None])
    regularized=gram+ALPHA*np.eye(len(gram))
    score=residual.T@error
    beta=score/np.diag(regularized)
    joint=np.linalg.solve(regularized,score)
    if not np.unique(h['y'][mask]).size==2:beta[:]=0.;joint[:]=0.
    return fresh,beta,joint


def read_one(h,z,past,new,j,entry):
    a,b=entry['first'],entry['second']
    ok=past['row_count']>0
    old=encoding(past['bits'][0,:,j])
    live=encoding(new['bits'][0,:,j])
    inv=np.column_stack([old,old.any(1)])
    test=np.column_stack([live,live.any(1)])
    fresh,beta,_=innovation(h,z,inv,test,a,b,ok)
    _,_,group=innovation(h,z,old,live,a,b,ok)
    strength=np.maximum(0.,beta[:K])
    def combined(bits,coeff= strength,adjust=True):
        draw=bits if bits.dtype==bool else encoding(bits)
        x=draw*fresh[:,:K]if adjust else draw
        return np.sum(x*coeff,axis=1)/np.sqrt(draw.sum(1).clip(min=1))
    def other(bits):
        x=encoding(bits)
        v,_,_=innovation(h,z,old,x,a,b,ok)
        return (v*strength).sum(1)/np.sqrt(x.sum(1).clip(min=1))
    raw,plain,_=conditional(h,old,ok,a,b)
    plan=dict(surprise=combined(live),ordinary=combined(live,adjust=False),
        unrestricted=combined(live,beta[:K]),concept=fresh[:,-1]*max(beta[-1],0.),
        net=combined(live,group),heading=other(new['heading'][:,j]),
        title=other(new['bits'][VIEWS.index('heading'),:,j]),recent=other(new['bits'][1,:,j]),
        unedited=combined(live,np.maximum(plain,0.),False),joint=combined(live,np.maximum(group,0.)))
    return plan,dict(beta=beta.tolist(),weight=group.tolist(),n=inv.sum(0).astype(int).tolist())


def read_all(t,s,name):
    h,z=history(t,s)
    past,items=material(t,h['ix'],name)
    new,records=material(t,z['ix'],name);assert items==records
    n,m=new['idx'].shape[1:]
    values=np.zeros((len(STYLES),n,m))
    coeff=[]
    for j,entry in enumerate(items):
        selected,c=read_one(h,z,past,new,j,entry)
        coeff.append(c)
        for mode,v in selected.items():values[STYLES.index(mode),:,j]=v
    # A delayed material control. Don't fill a missing old retrieval with a later one.
    all_=np.r_[h['ix'],z['ix']]
    at=np.searchsorted(all_,z['ix'])-1
    assert np.min(at)>=0
    times=np.r_[h['times'],z['times']]
    for i in range(n):
        while at[i]>=0 and times[at[i]]>=z['times'][i]:at[i]-=1
    assert np.min(at)>=0 and np.all(times[at]<z['times'])
    previous_docs,_=material(t,all_[at],name)
    for j,entry in enumerate(items):values[-1,:,j]=read_one(h,z,past,previous_docs,j,entry)[0][PRIMARY]
    assert np.isfinite(values).all()
    return dict(ids=z['ids'],ix=z['ix'],values=values.clip(-BOUND,BOUND),old=previous_docs['idx'][0],
        oldbits=previous_docs['bits'][0],oldstamp=previous_docs['stamp'][0]),dict(coeff=coeff,menu=items,
        past=digest(h['ids'].tolist()),end=int(h['end'].max()),cut=int(z['times'].min()),seen=len(h['ix']))


def mark(name,s):return ROOM/name/s/'complete.json'


def config(name,s):
    from value_last import receipt
    return dict(code=sha(Path(__file__)),name=name,stage=s,postings=sha(marker_(name)),
        earlier=[sha(receipt(a))for a in LOOP[:LOOP.index(s)+1]],seeds=list(SEEDS),seed=SEED,styles=list(STYLES),
        overlap=MIN,ridge=ALPHA,nuisance=NUISANCE,cap=BOUND,parents=[sha(Path(m.__file__))for m in
            (value_quarry,value_literalread,value_literalgain,value_proceeds)])


def build(name,s):
    f=mark(name,s);spec=config(name,s);tic=monotonic()
    if f.exists():
        for t in TASKS:load(t,s,name)
        return
    assert not (OUT/'frozen.json').is_file()
    files={}
    for t in TASKS:
        q=f.parent/(t+'.json');p=q.with_suffix('.npz')
        if not q.exists():
            start=monotonic();d,meta=read_all(t,s,name)
            if not p.exists():save_npz(p,**d)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in d.items():np.testing.assert_array_equal(src[k],v)
            publish(q,dict(cfg=spec,report=meta,file=sha(p),seconds=monotonic()-start,utc=utc()))
        m=read(q)
        assert m['cfg']==spec and sha(p)==m['file']
        files[t]=sha(q)
    publish(f,dict(cfg=spec,files=files,seconds=monotonic()-tic,utc=utc()))
    print(utc(),name,s,round(monotonic()-tic,2))


@lru_cache(48)
def load(t,s,name=TIGHT):
    f=mark(name,s);q=f.parent/(t+'.json');p=q.with_suffix('.npz')
    m=read(f);r=read(q)
    assert m['cfg']==r['cfg']==config(name,s)and sha(q)==m['files'][t]and r['file']==sha(p)
    z=state(t,s);a,b=current(z);d,items=material(t,z['ix'],name)
    assert r['report']['menu']==items and r['report']['end']<r['report']['cut']==z['times'].min()
    with np.load(p,allow_pickle=False)as src:d.update(dict(src))
    for key in ('ids','ix'):np.testing.assert_array_equal(d[key],z[key])
    l=np.array([r['first']for r in items]);u=np.array([r['second']for r in items])
    ok=(a[:,None]==l[None])&(b[:,None]==u[None])
    assert np.all(d['oldstamp']<z['times'][:,None])
    return z,dict(**d,first=a,second=b,menu=items,eligible=ok,allowed=reach(z),coeff=r['report']['coeff'])


def receipts(d,mode):
    if mode=='previous':return d['old'],d['oldbits'],d['oldstamp']
    i=select(mode)
    return d['idx'][i],(d['heading']if mode=='heading'else d['bits'][i]),d['stamp'][i]


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',nargs='+',choices=LOOP);a=p.parse_args()
    for name in RANGE:
        for s in a.stage:build(name,s)
