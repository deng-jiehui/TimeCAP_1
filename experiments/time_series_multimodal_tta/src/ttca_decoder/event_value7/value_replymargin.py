"""Assess how earlier answers could change today's decision, centering past forecast errors before use."""
from value_replyorder import (np,digest,sha,Path,publish,table,OUT,SEED,SEEDS,ArgumentParser,monotonic,
        read,utc,lru_cache,TASKS,TRAIN,CLOSE,PREP,LOG,Counter,PRIMARY,PRIOR,CLOUD,weights,EPSILON,ENOUGH,
        MAXIMUM,TOL,names,headings,possible,ALIGNED,prior,combine,enabled,ingredient,amounts,evaluate_actions,
        subset_,choose,price,options,offer,ABOUT,STATS)
from value_replyprobe import moved,cuts,bids,UNIT,START,TRAIN_WIDTH
import value_replyorder,value_replyprobe,value_purchases

SPACE=PREP/'margin'
STUDY=SPACE/'costs.json'
CENTRED='centered'
AVERAGE='average'
NAIVE='local'
DO_NOTHING='retain'
STATIC='past'
ALL=(CENTRED,AVERAGE,NAIVE,STATIC,DO_NOTHING)


def centered(e,w):
    return e-(e*w[:,None]).sum(0)/w.sum()


def apply(p,shift,scale):
    # p is one prediction with all three original seeds. All shifts are from matured earlier dates.
    top=p.mean(0).argmax()
    x=shift[...,top]
    w=np.where(x>0.,scale[None,:,1],np.where(x<0.,scale[None,:,0],0.))
    w=np.where(np.max(np.abs(shift),axis=-1)>TOL,w,0.)
    d=moved(p[:,None,None,:],shift[None])
    delta=w[None,:,:,None]*(d-p[:,None,None,:])
    return delta,w


def evidence(datum,shift,scale,resid,kernel):
    p,off,slope,old=datum
    change,w=apply(p,shift,scale)
    baseline=off+slope*p
    np.testing.assert_array_equal(old,baseline.argmax(-1))
    scores=off[:,None,None,:]+slope[:,None,None,:]*(p[:,None,None,:]+change)
    after=scores.argmax(-1)
    compare=after!=old[:,None,None]
    adjust=centered(resid,kernel)
    gain=((change*adjust[None,:,None,:]).sum(-1)-.5*(change*change).sum(-1)).mean(0)
    # Contrast of class rewards. The centered residuals are influence terms, not probabilities.
    ii=np.arange(len(p))[:,None,None];rows=np.arange(len(resid))[None,:,None]
    net=(adjust[rows,after]-adjust[:,old].T[:,:,None]+p[ii,after]-p[ii,old[:,None,None]]).mean(0)
    changed=compare.any(0)
    net=np.where(changed,net,0.)
    use=(w>0)&(np.max(np.abs(shift),axis=-1)>TOL)
    assert not np.any(net[~use])and not np.any(gain[~use])
    g=(kernel@gain)/kernel.sum();n=(kernel@net)/kernel.sum()
    on=(use.sum(0)>=ENOUGH)&(g>TOL)&(n>TOL)
    # A request has to provide both information and a chance to change a decision beneficially.
    benefit=np.where(on,np.sqrt(np.maximum(g*n,0.)),0.)
    return np.stack([benefit,n,g,changed.sum(0),use.sum(0),compare.mean(0).sum(0)],-1)


def hard(y,p):
    return np.eye(p.shape[-1])[y]-p


def details(z,i,history,a,y):
    q=z['p'][:,i];g=weights(q.mean(0,keepdims=True),history['p'])[0]
    labels=hard(y,history['p'])
    datum=[z[k][:,i]for k in ('p','off','slope','pred')]
    return evidence(datum,history['shift'],a,labels,g)


def elapsed(t):
    x=ingredient(t,1)
    z=subset_(combine(t),x['index'])
    np.testing.assert_array_equal(z['ids'],x['ids'])
    assert max(combine(t)['end'][ingredient(t,0)['index']])<min(z['times'])
    return z,x


def replay(z):
    ix=np.arange(len(z['ids']))
    start=len(ix)*START//TRAIN_WIDTH
    while start<len(ix)and z['times'][start]==z['times'][start-1]:start+=1
    newer=ix[start:]
    for rows in cuts(subset_(z,newer)):
        use=newer[rows]
        prev=np.flatnonzero(z['end']<min(z['times'][use]))
        assert len(prev)>=ENOUGH and max(prev)<min(use)
        yield prev,use


def select(a,i):return {k:v[i]for k,v in a.items()}


def prepare(t):
    z,x=elapsed(t)
    prev=ingredient(t,0);alpha=amounts(prev)
    d=evaluate_actions(z,x,alpha)
    h=headings(t)
    alt=possible(z)
    rows=[]
    for older,now in replay(z):
        past=select(x,older)
        anchor=z['p'][:,now].mean(0)
        earlier=options(prev,anchor)
        r=price(select(d,older),anchor,past['p'])
        for j,i in enumerate(now):
            proposal={AVERAGE:choose(r)[j],NAIVE:choose(earlier)[j],
                     STATIC:choose(bids(prev,prev['p'][:1],'global'))[0],DO_NOTHING:-1}
            if alt[i]:
                u=details(z,i,past,alpha,z['y'][older])
                proposal[CENTRED]=choose(u[None,:,0])[0]
            else:proposal[CENTRED]=-1
            for k in ALL:
                field=int(proposal[k])if alt[i]else -1
                assigned=field>=0
                def event(v):return float(d[v][i,field])if assigned else 0.
                rows.append(dict(task=t,arm=k,id=str(z['ids'][i]),i=int(i),time=int(z['times'][i]),
                    through=int(max(z['end'][older])),exposed=int(alt[i]),item=field,name=h[field]if assigned else '',
                    quote=float(u[field,0])if k==CENTRED and assigned else 0.,
                    observed=event('seen'),used=event('active'),changed=event('changed'),
                    gain=event('gain'),net=event('delta')))
    return rows


def config():
    return dict(seeds=list(SEEDS),seed=SEED,history=sha(LOG),source=sha(Path(__file__)),cap=MAXIMUM,
           fixed=sha(ALIGNED),archive=sha(ABOUT),arms=list(ALL),minimum=ENOUGH,split=[START,TRAIN_WIDTH],
           batch=UNIT,dependencies=[sha(Path(u.__file__))for u in (value_replyorder,value_replyprobe,value_purchases)])


def measure(rows,arm):
    r=[v for v in rows if v['arm']==arm]
    return dict(arm=arm,n=len(r),assigned=sum(v['item']>=0 for v in r),
        diversity=len(set(v['item']for v in r if v['item']>=0)),
        **{k:sum(v[k]for v in r)for k in ('exposed','observed','used','changed','gain','net')})


def run():
    if STUDY.exists():study();return
    tic=monotonic();spec=config()
    raw=[];aggregate=[];files={}
    for t in TASKS:
        if not enabled(t):continue
        f=SPACE/(t+'.json')
        if not f.exists():publish(f,dict(config=spec,rows=prepare(t)))
        r=read(f);assert r['config']==spec
        entries=r['rows'];files[t]=sha(f);raw+=entries
        for a in ALL:
            u=measure(entries,a)
            aggregate.append(dict(task=t,**u))
        print(utc(),t,measure(entries,CENTRED),flush=True)
    for a in ALL:
        # Diversity in this combined line refers to column IDs only within a task.
        d=measure(raw,a);d['diversity']=sum(v['diversity']for v in aggregate if v['arm']==a)
        print(utc(),a,d,flush=True)
        aggregate.append(dict(task='total',**d))
    publish(STUDY,dict(config=spec,files=files,rows=table(STUDY.with_suffix('.csv'),raw),
        audit=table(SPACE/'summary.csv',aggregate),utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def study():
    d=read(STUDY)
    assert d['config']==config()and d['rows']==sha(STUDY.with_suffix('.csv'))and d['audit']==sha(SPACE/'summary.csv')
    return d


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
