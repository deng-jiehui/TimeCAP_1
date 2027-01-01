"""Train one query-blind material reader before applying any auction. Only past automatic issues set scale."""
from value_dailyoffers import (HOME,EARLY,TRAIN,CLOSE,SEED,SEEDS,TASKS,SETUP,DAY,monotonic,utc,Path,sha,
    digest,np,publish,save_npz,table,ArgumentParser,lru_cache,read,normalize,informative,state,Counter,
    defaultdict,DIM,PLANNED,TODAY,SCHEDULED,CAUSES,receipt,catalog,volume,final,AUTO,RAW,WAYS,ids,
    counts,admission,decisions,assign,catalogue,ALONE,PREFERRED,ROBOT,take,possible,bids,LEARN,FIX,
    ROUTES,PRIOR,PRIMARY,CLOUD,base,metadata,PHASES,OFFER,BOOK,POLICY,CONTENT,HEADER,READ,
    offers,note as paid,orders,reserve,CELLS,TARGETS)
from value_bodyresponse import (fit,evaluate_keys,prior,MAXIMUM,ENOUGH,RIDGE,REGULARIZATION,
    EPSILON,condition,direction,evaluate,partitions)
from value_phraseplanseq import early,targets
from value_searchrevision import past,feedback
from value_purchases import value
import value_dailyoffers,value_bodyresponse,value_phraseplanseq,value_searchrevision,value_purchases,value_bodypolicy


def clean_slate(d):
    # A calendar day, not a paragraph, is the example. Do not fit the common reader on new schedules.
    a=d['first'];slots=np.full((len(a)-1,max(1,int(np.max(np.diff(a))))),-1,int)
    for i,(lo,hi) in enumerate(zip(a,a[1:])):
        j=np.arange(lo,hi)
        u=j[~d['planned'][j]]
        slots[i,:len(u)]=u
    return slots


def learn(t,key):
    z,ix=early(t);d=volume(t,EARLY)
    y=np.full(len(z['ix']),-1,int);y[ix]=targets(t,z,ix)
    assert max(z['end'][ix])<min(state(t,TRAIN)['times'])
    np.testing.assert_array_equal(z['ix'],d['ix'])
    slots=clean_slate(d)
    # The slots are unranked returned documents. The generic solver uses RAW for equal day weights.
    return fit(z,ix,y,[dict(author=RAW)]*slots.shape[1],slots,d[key])


def strength(p,truth,v,w):
    # A one-parameter nonnegative logit response. No intercept, forecast-dependent offset or topic ID.
    assert v.shape[:2]==w.shape and v.shape[0]==len(p)==len(truth)
    assert np.min(truth)>=0 and np.max(w.sum(1))<=1.+EPSILON
    n=int(np.count_nonzero(w.sum(1)))
    amplitude=np.sqrt(float(np.sum(w[:,:,None]*v*v))/max(1,n))
    if amplitude<=EPSILON or n<ENOUGH:return n,amplitude,0.
    x=v/amplitude
    prior=(x*p[:,None]).sum(-1)
    actual=np.take_along_axis(x,truth[:,None,None],axis=-1)[...,0]
    gradient=float(np.sum(w*(actual-prior)))
    curvature=float(np.sum(w*((x**2*p[:,None]).sum(-1)-prior**2)))
    ratio=max(0.,gradient)/(RIDGE+max(0.,curvature))
    return n,amplitude,ratio/amplitude


def clip(x):
    out=x/np.maximum(1.,np.max(np.abs(x),axis=-1,keepdims=True)/MAXIMUM)
    assert np.isfinite(out).all()and np.all(np.abs(out)<=MAXIMUM+EPSILON)
    return out


def evaluate_reader(obj,p,slots,x):
    raw=evaluate_keys(obj,p,slots,x)
    return clip(raw*obj['scale'])


def practice(t,key):
    model=learn(t,key)
    z,ix,y,cut=past(t)
    assert np.max(z['end'][ix])<cut and min(v['before']for v in feedback()[t].values())==cut
    p=z['p'].mean(0)[ix];d=volume(t,TRAIN)
    slots=offers(t,TRAIN)[TODAY][ix]
    w=counts(ids(final()[t]),slots)
    raw=evaluate_keys(model,p,slots,d[key])
    n,amplitude,factor=strength(p,y[ix],raw,w)
    moves=clip(raw*factor)
    gain,net=evaluate(z,ix,moves,y)
    h=dict(brier=gain,net=net,direction=direction(p,moves))
    gate=admission(h,w)
    model.update(scale=np.array(factor),gate=gate,cut=np.array(cut))
    audit=dict(task=t,view=key,learn=int(model['n']),practice=n,raw_rms=float(amplitude),
            scale=factor,lower=bool(gate[0]),raise_=bool(gate[1]),gain=float(np.sum(w*gain)),
            net=float(np.sum(w*net)),fence=int(cut))
    return model,audit


def outcome(t,name,obj):
    z,ix,y=prior(t)
    held=np.concatenate([q for _,q in partitions(z,ix)])
    assert z['times'][held].min()>=obj['cut'] and z['end'][held].max()<min(state(t,CLOSE)['times'])
    assert all(int(r['before'])<=min(z['times'][held])for r in feedback()[t].values())
    d=volume(t,TRAIN);p=z['p'].mean(0)[held]
    roster=final()[t];slots=offers(t,TRAIN)[name][held]
    edits=evaluate_reader(obj,p,slots,d[CONTENT])
    sign=direction(p,edits);ok=decisions(obj['gate'],sign)
    gain,net=evaluate(z,held,edits,y)
    on=np.max(np.abs(edits),axis=-1)>EPSILON
    h=dict(ix=held,p=p,brier=np.where(ok,gain,0.),net=np.where(ok,net,0.),active=on,
           offered=slots>=0,allowed=ok,first=z['times'][held],mature=z['end'][held])
    bids_,_=value(h['brier'],h['net'],on,np.ones((1,len(held))))
    log=[]
    for j,r in enumerate(roster):
        log.append(dict(library=name,**r,n=len(held),hits=int(h['offered'][:,j].sum()),
              used=int(ok[:,j].sum()),flips=float(np.sum(np.abs(net[:,j])*ok[:,j])),
              raw=float(gain[:,j].sum()),raw_net=float(net[:,j].sum()),gain=float(h['brier'][:,j].sum()),
              net=float(h['net'][:,j].sum()),value=float(bids_[0,j])))
    return h,log


def spec():
    return dict(choices=sha(paid(TRAIN)),history=sha(receipt(EARLY)),seed=SEED,seeds=list(SEEDS),
           script=sha(Path(__file__)),scale_ridge=RIDGE,fit_control=REGULARIZATION,cap=float(MAXIMUM),
           prior=sha(SETUP),automatic=list(AUTO),proposer=list(WAYS),
           code=[sha(Path(m.__file__))for m in (value_dailyoffers,value_bodyresponse,
                 value_phraseplanseq,value_searchrevision,value_purchases,value_bodypolicy)])


def save_credit():
    start=monotonic();cfg=spec()
    if POLICY.exists():assert read(POLICY)['spec']==cfg;return
    files={};stats=[];examples=[]
    for t in TASKS:
        if t not in informative():continue
        ref=OFFER/('credit_'+t+'.json');dest=ref.with_suffix('.npz')
        if not ref.exists():
            params={};audits=[];statistics=[]
            for key in READ:
                obj,report=practice(t,key)
                audits.append(report)
                params.update({key+'_'+a:v for a,v in obj.items()})
                if key!=CONTENT:continue
                for name in CAUSES:
                    h,b=outcome(t,name,obj)
                    params.update({name+'_'+a:v for a,v in h.items()});statistics+=b
            if dest.exists():
                with np.load(dest,allow_pickle=False)as d:
                    for k,v in params.items():np.testing.assert_array_equal(d[k],v)
            else:save_npz(dest,**params)
            publish(ref,dict(spec=cfg,file=sha(dest),scale=audits,prices=statistics))
        a=read(ref)
        assert a['spec']==cfg and a['file']==sha(dest)
        files[t]=sha(ref);stats+=a['scale'];examples+=a['prices']
        print(utc(),t,round(a['scale'][0]['scale'],4),sum(v['value']>0. for v in a['prices']),
              round(monotonic()-start,2),flush=True)
    publish(POLICY,dict(spec=cfg,files=files,models=table(OFFER/'reader.csv',stats),
                 prices=table(POLICY.with_suffix('.csv'),examples),utc=utc(),seconds=monotonic()-start))


@lru_cache(28)
def stored(t,key):
    if t not in informative():return {}
    ref=OFFER/('credit_'+t+'.json');dest=ref.with_suffix('.npz')
    x=read(POLICY)
    assert x['spec']==spec()and x['files'][t]==sha(ref)and read(ref)['file']==sha(dest)
    with np.load(dest,allow_pickle=False)as d:return {a[len(key)+1:]:d[a]for a in d.files if a.startswith(key+'_')}


if __name__=='__main__':ArgumentParser().parse_args();save_credit()
