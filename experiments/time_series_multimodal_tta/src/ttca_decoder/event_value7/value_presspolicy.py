"""Shared post-retrieval shrinkage. Only later matured dates price each question or its abstention."""
from value_pressupdate import (DEST,HEAD,BODY,TASKS,SEED,SEEDS,sha,Path,read,digest,utc,np,ArgumentParser,
     monotonic,publish,Counter,lru_cache,table,query,signature,TRAIN,EARLY,EPSILON,TOL,FACT,HIDE,FLIP,
     PLANS,READY,IDLE,remembered,receipt,context,past,actions,learn,gain,reward,take,order,ASK,LEARN,
     NEG,NEWEST,POOL,returns,slot,FITSTAGES,START,TRAIN_WIDTH,UPDATED,BLIND,REVERSE,STYLES,CUE,VECTOR,
     SWAP,SEALED,plan,vectors,retrieve)
from value_articlecontrast import (channels,frame,folder,WHEN,PRIOR,PRIMARY,CLOUD,ROUTES,base,PHASES,
      ENOUGH,normalize,informative,save_npz,MAXIMUM,CLOSE,absent,moved,delivery,strict)
from value_contrastfeedback import READ,frame_,sums
from value_linecredit import (select,bids,LEARN as PURCHASE,FIX,possible)
from value_purchases import value
from value_panel import posterior
from value_dailyoffers import bank
import value_articlecontrast,value_pressupdate,value_linecredit,value_purchases,value_contrastfeedback

HOME=DEST/'learn'
CONFIG=HOME/'complete.json'
ATLAS=STYLES+tuple(k+CUE for k in STYLES)
AUTO=(ASK,NEWEST,LEARN)
MAIN=UPDATED+CUE
HYPOTHESES=(FACT,FACT+CUE,UPDATED,MAIN)
ALL=AUTO+ATLAS+(POOL,)
SIGNS=(-1.,1.)


def passage(step,idx):
    output=np.zeros((len(idx),step.shape[1]))
    output[idx>=0]=step[idx[idx>=0]]
    return output


def correct(p,step,strength):
    alt=moved(p,step[None])
    # Blend probabilities, not log odds. Explicit equality guards prevent small ghost updates.
    keep=(strength<=0.)|(np.max(abs(step),axis=1)<=TOL)
    return np.where(keep[None,:,None],p,p+strength[None,:,None]*(alt-p))


def side(p,step):
    j=p.mean(0).argmax(1)
    return np.sign(step[np.arange(len(j)),j])


def coefficient(terms):
    # Bounded least squares for one scalar, with one vote per historical date.
    n=sum(a for a,b in terms);d=sum(b for a,b in terms)
    if d<=TOL:return 0.
    return float(np.clip(n/d,0.,1.))


def projection(b,view,allowed):
    assert b['s']in FITSTAGES
    pos=b['pos'];ix=b['ix'][pos]
    z=b['z'];p=z['p'][:,ix]
    truth=np.eye(p.shape[-1])[b['y'][pos]][None]
    diff=b['d'][view];direct=side(p,diff)
    step=moved(p,diff[None])-p
    w=b['weight']*np.isin(ix,allowed)
    num=np.sum((truth-p)*step,axis=-1).mean(0)
    den=np.sum(step**2,axis=-1).mean(0)
    return [(float((w*(direct==v))@num),float((w*(direct==v))@den))for v in SIGNS]


def pricing(a,b,view,paid):
    x=projection(a,view,a['ix']);y=projection(b,view,paid)
    return [coefficient(pair)for pair in zip(x,y)]


def multiplier(p,step,alpha):
    s=side(p,step)
    return np.where(s>0,alpha[1],np.where(s<0,alpha[0],0.))


def score(b,pred,prob):
    ix=b['ix'];truth=np.eye(prob.shape[-1])[b['y']][None];g=b['z']
    loss=.5*(((g['p'][:,ix]-truth)**2-(prob-truth)**2).sum(-1)).mean(0)
    net=((pred==b['y']).astype(float)-(g['pred'][:,ix]==b['y'])).mean(0)
    return loss,net


def reserve_benchmark(a,b,view,paid):
    assert a['s']==EARLY and b['s']==TRAIN
    # The non-LLM competitor gets the same two histories as the revised proposal.
    d=np.zeros(a['v'].shape[1])
    for q,mask in ((a,a['ix']),(b,paid)):
        w=q['weight']*np.isin(q['ix'][q['pos']],mask)
        d+=(w*reward(q,view))@q['v']
    return normalize(d)if np.linalg.norm(d)>TOL else np.zeros_like(d)


def results(b,view,arm,idx,alpha):
    z=b['z'];ix=b['ix'];d=b['d'];p=z['p'][:,ix]
    step=d[view+'_set']if arm==POOL else passage(d[view],idx)
    prob=correct(p,step,multiplier(p,step,alpha))
    pred=(z['off'][:,ix]+z['slope'][:,ix]*prob).argmax(-1)
    g,n=score(b,pred,prob)
    used=np.any(prob!=p,axis=(0,2))
    assert np.all((idx>=0)|~used)
    return dict(brier=g,net=n,active=used,seen=idx>=0,index=idx)


def all_arms(t,g):
    return AUTO+tuple(a for a,r in plan()[t].get(g,{}).items()if r['status']==READY)+(POOL,)


def answers(b,view,direction):
    t=b['task'];g=slot(b['key'],view)
    auto=actions(b,direction)
    ids={k:auto[k]for k in AUTO}
    for k,r in plan()[t].get(g,{}).items():
        if r['status']==READY:ids[k]=retrieve(b,r,vectors())
    # A full set needs a separate cost ledger. Its first index is only a presence flag.
    ids[POOL]=np.where(b['count']>0,b['ptr'][:-1],-1)
    assert list(ids)==list(all_arms(t,g))
    for x in ids.values():np.testing.assert_array_equal(x>=0,b['count']>0)
    return ids


def stats(t,g,arm,score_,mask,comparison,alpha):
    a,n=score_['brier'],score_['net']
    price=value(a[mask,None],n[mask,None],score_['active'][mask,None],np.ones((1,int(mask.sum()))))[0]
    def total(v):return float(v[mask].sum())
    return dict(task=t,key=g,arm=arm,windows=int(mask.sum()),received=int(total(score_['seen'])),
        changed=int(total(score_['active'])),brier=total(a),net=total(n),price=float(price[0,0]),
        swaps=None if arm==POOL else int(total(score_['index']!=comparison['index'])),
        over_literal=total(a-comparison['brier']),net_over_literal=total(n-comparison['net']),
        lower=float(alpha[0]),raise_=float(alpha[1]))


def calculate(t):
    z,paid,y,fence=past(t)
    report=[];coef=[];delta=[];channels_=[];ledger=[]
    for source in channels(t):
        a=context(t,EARLY,source);b=context(t,TRAIN,source)
        assert a['z']['end'][a['ix']].max()<b['z']['times'][b['ix']].min()
        assert max(z['end'][paid])<fence
        eligible=b['z']['times'][b['ix']]>=fence
        for view in READ:
            g=slot(source,view);alpha=pricing(a,b,view,paid)
            vec=reserve_benchmark(a,b,view,paid)
            by_arm=answers(b,view,vec)
            controls=results(b,view,ASK,by_arm[ASK],alpha)
            section=len(coef)
            coef.append(alpha);delta.append(vec)
            channels_.append(dict(key=g,source=str(source),view=view,clock=pricing(a,b,WHEN,paid)))
            for arm,idx in by_arm.items():
                x=controls if arm==ASK else results(b,view,arm,idx,alpha)
                report.append(stats(t,g,arm,x,eligible,controls,alpha)|dict(section=section))
                ledger.append({k:q[eligible]for k,q in x.items()})
    assert ledger
    ix=b['ix'][eligible]
    assert z['times'][ix].min()>=fence and max(z['end'][ix])<min(base(t,CLOSE,PRIOR)['times'])
    book={k:np.stack([r[k]for r in ledger],axis=1)for k in ledger[0]}
    return report,channels_,dict(**book,ix=ix,p=z['p'][:,ix].mean(0),alpha=np.stack(coef),vec=np.stack(delta))


def spec():
    return dict(seed=SEED,seeds=list(SEEDS),algorithm=sha(Path(__file__)),primary=MAIN,
         proposals=sha(SEALED),vectors=sha(receipt(VECTOR)),record=[sha(folder(s))for s in FITSTAGES],
         sample=ENOUGH,limit=MAXIMUM,scope=[START,TRAIN_WIDTH],auto=list(AUTO),
         code=[sha(Path(m.__file__))for m in (value_articlecontrast,value_contrastfeedback,
                     value_pressupdate,value_purchases,value_linecredit)])


@lru_cache(7)
def prior(t):
    f=HOME/(t+'.json');dest=f.with_suffix('.npz')
    cfg=read(CONFIG);assert cfg['spec']==spec()
    if t not in informative()or not channels(t):return [],[],{}
    assert cfg['files'][t]==sha(f)
    d=read(f);assert d['spec']==cfg['spec']and d['file']==sha(dest)
    with np.load(dest,allow_pickle=False)as a:return d['rows'],d['sources'],dict(a)


def run():
    tic=monotonic();h=spec()
    if CONFIG.exists():
        for t in TASKS:prior(t)
        return
    data=[];files={}
    for t in TASKS:
        if not channels(t):continue
        r=HOME/(t+'.json');dest=r.with_suffix('.npz')
        if not r.exists():
            report,groups,book=calculate(t)
            if dest.exists():
                with np.load(dest,allow_pickle=False)as old:
                    for k,v in book.items():np.testing.assert_array_equal(old[k],v)
            else:save_npz(dest,**book)
            publish(r,dict(spec=h,file=sha(dest),sources=groups,rows=report))
        d=read(r)
        assert d['spec']==h and d['file']==sha(dest)
        data.extend(d['rows']);files[t]=sha(r)
        print(utc(),t,len(d['rows']),sum(q['price']>0 for q in d['rows']),round(monotonic()-tic,1),flush=True)
    publish(CONFIG,dict(spec=h,files=files,score=table(CONFIG.with_suffix('.csv'),data),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.parse_args();run()
