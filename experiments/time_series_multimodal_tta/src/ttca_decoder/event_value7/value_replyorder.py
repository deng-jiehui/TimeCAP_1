"""Price each question against no search using a previously fitted keep option, then reserve the queries."""
from value_replymatch import (np,digest,sha,Path,publish,table,OUT,SEED,SEEDS,ArgumentParser,monotonic,
      read,utc,lru_cache,TASKS,TRAIN,CLOSE,PREP,PLAN,DRAFT,WORD,FINAL,RETRY,WORDS,LOG,folders,resolve,
      samples,quantities,combine,prior,enabled,STATS,headings,read_query,options,flags,names,response_,
      revealed,weights,request,settings,verify,submit,confirm,accepted,parsed,merge,possible,MEASURES,
      Counter,READY,IDLE,PRIMARY,PRIOR,CLOUD,MAXIMUM,TOL,EPSILON,ENOUGH,amounts,moved,bids,PURCHASE,
      offer,ABOUT,subset_,ALIGNED,STAGES,EPS)
from value_replytrain import (TRUST,ASSIGNMENTS,FACTUAL,HIDDEN,BACKWARD,dest as generated,revised)
from value_purchases import value
import value_replytrain,value_replymatch,value_purchases,value_boundaryorders,value_incrementbook

TRIAL='replydecision'
BOOK=PREP/'reserved'
TICKET=BOOK/'manifest.json'
PEER='priced'
FEWER='priced_same_day'
EARLY='earlier_price'
EARLY_SAME='early_same_day'
FORCE='all_exact'
ALWAYS='remove_stop'
STOP_FREE='free_of_model_stop'
COMMON='common_'
ALLQUERIES=tuple(k+e for k in (RETRY,*ASSIGNMENTS)for e in ('',WORDS))
TWO=(TRUST,FACTUAL,RETRY+WORDS,RETRY)
CONTROL=(PEER,FEWER,EARLY,EARLY_SAME,FORCE,ALWAYS,STOP_FREE)
ARMS=(*ALLQUERIES,*CONTROL,*(COMMON+k for k in TWO))
NO=-1
UNRESOLVED='unresolved'
UNPROFITABLE='unprofitable'
PAY='reserve'
PARTS=('gain','delta','active','seen','changed','scale')
EPS_ABS=1.e-9


def ingredient(t,period):
    return samples(quantities(t),period)


def evaluate_actions(z,h,a):
    # Learn how much of each answer to accept on the earlier period. Estimate the out-of-period utility next.
    p=z['p'][:,:,None,:]
    x=h['shift']
    forward=h['sign']
    w=np.where(forward>0,a[:,1],np.where(forward<0,a[:,0],0.))
    assert w.shape==h['hit'].shape and not np.any(w[~h['hit']])
    use=(w>0)&h['active']
    raw=moved(p,x[None])
    q=np.where(use[None,:,:,None],p+w[None,:,:,None]*(raw-p),p)
    pred=(z['off'][:,:,None,:]+z['slope'][:,:,None,:]*q).argmax(-1)
    old=z['pred'][:,:,None]
    label=z['y'][None,:,None]
    net=((pred==label)*1.-(old==label)).mean(0)
    change=(old!=pred).any(0)
    gain=w*h['numerator']-.5*w*w*h['denominator']
    assert not change[~use].any()and not np.any(gain[~use])
    assert (w>=0.).all()and (w<=1.).all()
    return dict(gain=gain,delta=net,active=use,seen=h['hit'],changed=change,scale=w)


def price(d,test,past):
    w=weights(test,past)
    unit=np.ones((1,len(past)))
    args=d['gain'],d['delta'],d['active']
    ordinary,_=value(*args,unit)
    local,_=value(*args,w)
    return np.sqrt(local*ordinary)


def choose(x):
    if x.shape[1]==0:return np.full(len(x),NO,int)
    return np.where(x.max(1)>0.,np.argmax(x,axis=1),NO)


def train(t):
    z=prior(t,CLOSE)
    p=z['p'].mean(0)
    n=len(p)
    if not enabled(t):
        return np.empty((n,0)),np.empty((n,0)),np.empty((0,2)),[]
    prev=ingredient(t,0);later=ingredient(t,1)
    a=amounts(prev)
    x=combine(t)
    assert max(x['end'][prev['index']])<min(x['times'][later['index']])
    assert max(x['end'][later['index']])<min(z['times'])
    train_=subset_(x,later['index'])
    np.testing.assert_array_equal(train_['ids'],later['ids'])
    received=evaluate_actions(train_,later,a)
    score=price(received,p,later['p'])
    initial=options(prev,p)
    # A request must be justified by the *actual keep rule*, not by a forced change.
    data=[dict(task=t,index=j,field=f,negative=float(a[j,0]),positive=float(a[j,1]),
       **{k:float(received[k][:,j].sum())for k in PARTS},
       available=int((score[:,j]>0).sum()),proposals=int((initial[:,j]>0).sum()))
       for j,f in enumerate(headings(t))]
    return score,initial,a,data


def qualify(j,score):
    if j<0:return NO,UNRESOLVED
    if score[j]<=0.:return NO,UNPROFITABLE
    return j,PAY


def initial_plan(t,groups,old,price_):
    available=possible(prior(t,CLOSE))if enabled(t)else np.zeros(len(price_),bool)
    positions=set(map(str,np.flatnonzero(available)))
    assert set(groups)==set(old)==positions
    q={k:np.full(len(price_),NO,int)for k in ALLQUERIES}
    raw=q[TRUST].copy()
    refused=np.zeros(len(price_),bool)
    audit=[]
    labels=headings(t)
    for v in sorted(groups,key=int):
        i=int(v)
        d=old[v]|groups[v]
        assert set(d)==set(ALLQUERIES)
        for k in ALLQUERIES:
            stem=k.removesuffix(WORDS)
            r=d[k];g=d[stem];word=r if stem!=k else None
            j,reason=resolve(t,g,word)
            q[k][i],status=qualify(j,price_[i])
            if g['status']!=READY:status=g['status']
            if k==TRUST:
                raw[i]=j
                refused[i]=g['status']==IDLE
            audit.append(dict(task=t,i=i,arm=k,topic=g['query'],query=r['query'],action=r['action'],
               status=g['status'],reason=reason,item=j,answer=labels[j]if j>=0 else '',
               amount=float(price_[i,j])if j>=0 else 0.,decision=status,request=int(q[k][i])))
    return q,raw,available,refused,audit


def supplement(q,raw,eligible,refused,price_,early):
    best=np.where(eligible,choose(price_),NO)
    before=np.where(eligible,choose(early),NO)
    purchase=q[TRUST]>=0
    common=np.logical_and.reduce([q[k]>=0 for k in TWO])
    assert (best[purchase]>=0).all()and not (purchase&refused).any()
    # The old, early-only recommender can lack support. Use the current price leader only on paid comparison dates.
    backup=np.where(before>=0,before,best)
    entire=np.where(raw>=0,raw,backup)
    extra={PEER:best,FEWER:np.where(purchase,best,NO),EARLY:before,EARLY_SAME:np.where(purchase,backup,NO),
       FORCE:raw,ALWAYS:np.where(purchase,q[TRUST],entire),
       STOP_FREE:np.where(refused,backup,q[TRUST])}
    for k in TWO:extra[COMMON+k]=np.where(common,q[k],NO)
    for k in (FEWER,EARLY_SAME):np.testing.assert_array_equal(extra[k]>=0,purchase)
    return extra,common


def manifest():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=CLOSE,history=sha(STATS),
        catalog=sha(ABOUT),sample=sha(ALIGNED),readings=sha(LOG),peer=sha(folders(CLOSE,FINAL)),
        updated=sha(generated(FINAL)),arms=list(ARMS),anchor=PRIMARY,minimum=ENOUGH,cap=MAXIMUM,
        parents=[sha(Path(v.__file__))for v in (value_replymatch,value_replytrain,value_purchases,
              value_boundaryorders,value_incrementbook)])


def setup():
    tic=monotonic()
    if TICKET.exists():reservations();return
    d=revised();before=read_query(CLOSE)
    spec=manifest()
    rows=[];ref=[];inventory={}
    for t in TASKS:
        z=prior(t,CLOSE)
        price_,early,a,info=train(t)
        q,raw,eligible,refused,audit=initial_plan(t,d[t],before[t],price_)
        extra,common=supplement(q,raw,eligible,refused,price_,early)
        q.update(extra)
        assert set(q)==set(ARMS)
        assert all(((v<price_.shape[1])&(v>=NO)).all()and not np.any((v>=0)&~eligible)for v in q.values())
        inventory[t]=dict(ids=digest(z['ids'].tolist()),context=digest(z['p'].tolist()),strength=a.tolist(),
                     common=common.tolist(),schedule={k:v.tolist()for k,v in q.items()})
        ref+=info;rows+=audit
        print(t,(price_>0).any(0).sum(),{k:int((v>=0).sum())for k,v in q.items()},flush=True)
    publish(TICKET,dict(config=spec,arms=inventory,hash=digest(inventory),actions=table(BOOK/'decisions.csv',rows),
           measurements=table(BOOK/'prices.csv',ref),seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def reservations():
    d=read(TICKET)
    assert d['config']==manifest()and d['hash']==digest(d['arms'])
    assert d['actions']==sha(BOOK/'decisions.csv')and d['measurements']==sha(BOOK/'prices.csv')
    return d['arms']


def orders(t):
    m=reservations()[t];z=prior(t,CLOSE)
    assert m['ids']==digest(z['ids'].tolist())and m['context']==digest(z['p'].tolist())
    return {k:np.array(m['schedule'][k],int)for k in ARMS},np.asarray(m['strength'],float).reshape(-1,2)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--training',action='store_true')
    if p.parse_args().training:
        for t in TASKS:
            d,e,a,rows=train(t)
            print(t,len(rows),len(d),int((choose(d)>=0).sum()),[(r['field'],r['available'],round(r['delta'],1),
               round(r['gain'],4))for r in rows if r['available']][:15],flush=True)
    else:setup()
