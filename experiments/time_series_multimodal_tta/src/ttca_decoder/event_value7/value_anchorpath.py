"""Reconstruct the active automatic comparator on each training prefix from immutable document readings.

First ask a semantic question, optionally seek independent confirmation, consult the publication calendar,
then make the prepaid exception query. A prefix never sees the next period's realized search rewards.
"""
from value_data import (np,Path,read,sha,save_npz,digest,publish,table,utc,monotonic,ArgumentParser,
     TASKS,SEED,SEEDS,OUT,lru_cache,Counter,defaultdict,training,stats,vote,SPEC,SETUP)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_linebatch import base,PRIOR,PRIMARY,CLOUD
from value_pricedesk import EARLY,TRAIN,CLOSE,PHASES
from value_trials import result,mark,pick
from value_actionloss import UNIT,EPSILON
from value_transfer import effects
from value_relay import newest,record_ids,MIN,SOURCES,metrics,condition,price
from value_subtype import CELLS,METHOD
from value_qualifier import AUTOMATIC
from unittest.mock import patch
import value_transfer,value_relay,value_semantic as sem,value_reroute as rr
import value_confirmation as cf,value_follow,value_ledgerday as led,value_counsel as cc
import value_subtype as sub,value_stipulate,value_qualifier as qu

SPACE=OUT/'settled_acquisition'
ROOT=SPACE/'automatic'
MODE='strict'
STAGES=('semantic','complete','calendar','strict')
COLUMNS=('p','pred','off','slope')
MATCHED=ROOT/'complete.json'


def subset(z,idx):
    return {k:v[:,idx]if k in COLUMNS else v[idx]for k,v in z.items()
             if k in (*COLUMNS,'ix','ids','times','end')}


def updated(z,p):
    return dict(z,p=p,pred=posterior(z,p))


def cuts(z):
    left=0;n=len(z['ids'])
    while left<n:
        end=min(n,left+UNIT)
        while end<n and z['times'][end]==z['times'][end-1]:end+=1
        yield np.arange(left,end)
        left=end


@lru_cache(8)
def stack(t,s):
    pack=effects(t,s)
    z,_,_,d,m=pack
    index={k:newest(d,v,len(z['ix']))for k,v in record_ids(d,m).items()}
    assert np.all(d['time']<z['times'][d['i']])
    return pack,index


@lru_cache(7)
def similarities(t):
    # Only text-to-text similarities are reused. The list of eligible keys is rebuilt from each prefix.
    v=sem.semantic(t,CLOSE)[0]
    return {tuple(d['key']):(d['title'],w)for d,w in zip(sem.topics(t,CLOSE),v,strict=True)}


def candidates(t,until):
    (z,_,_,d,m),index=stack(t,TRAIN)
    keep=z['end']<until
    if keep.sum()<MIN:return [],-1,[],keep
    y=training(t)[z['ix'][keep]]
    p=z['p'][:,keep];pred=z['pred'][:,keep];support=[]
    for key,pos in sorted(index.items()):
        j=pos[keep];ok=j>=0
        if ok.sum()<MIN:continue
        first=j[ok][0]
        views={}
        for view in SOURCES:
            changes=np.where(ok[:,None],m[view][j],0.)
            if np.any(changes):
                views[view]={'true':metrics(z,keep,y,p,pred,changes)}
        if 'domestic'not in views:continue
        title=str(d['name'][first])
        title_,similarity=similarities(t)[key]
        assert title==title_
        value=price(dict(views=views),'replicated')*max(0.,similarity)
        support.append(dict(key=list(key),title=title,pay=value,sim=float(similarity)))
    if not support:return [],-1,[],keep
    j=int(np.argmax([a['pay']for a in support]))
    if support[j]['pay']<=0.:return support,-1,[],keep
    # Confirmation is trained against the same first selection, before the present decision batch.
    with patch.multiple(cf,limit=lambda *_:until,effects=lambda *args:stack(*args)[0],
                        topics=lambda *_:support):
        measures=cf.earlier(t,CLOSE,TRAIN,j)
    offers=[]
    for i,r in enumerate(support):
        q=cf.cost([measures],i,'complete','common')
        if q and r['sim']>cf.EPS:
            offers.append(dict(index=i,score=float(r['sim']*q['value']),beta=q['beta']))
    return support,j,sorted(offers,key=lambda r:-r['score']),keep


def route(t,s,z,idx,cut):
    prefix,j,extra,keep=candidates(t,cut)
    blank=np.full(len(idx),-1,int)
    orders=[blank.copy(),blank.copy()]
    names=['','']
    if j<0:return z,z,orders,names
    (_,_,_,d,signals),index=stack(t,s)
    key=tuple(prefix[j]['key']);names[0]=' '.join(key)
    (past,_,_,_,old),addresses=stack(t,TRAIN)
    known=addresses[key]
    memory=old['domestic'][known[(known>=0)&keep]]
    assert past['end'][keep].max()<cut
    offer=rr.possible(z,np.vstack([np.zeros_like(memory[:1]),memory]))
    orders[0][offer]=j
    now=index[key][idx]if key in index else blank
    active=offer&(now>=0)
    signal=np.where(active[:,None],signals['domestic'][now],0.)
    first=updated(z,condition(z['p'],signal))
    if not extra:return first,first,orders,names
    agent=extra[0];choice=agent['index'];target=tuple(prefix[choice]['key'])
    names[1]=' '.join(target)
    follow=(first['pred']!=z['pred']).any(0)
    orders[1][follow]=choice
    pos=index[target][idx]if target in index else blank
    take=follow&active&(pos>=0)&(d['issuer'][now]!=d['issuer'][pos])&(
          d['key'][now]!=d['key'][pos])&(d['body'][now]!=d['body'][pos])
    after=cf.revise(z['p'],signal,np.where(take[:,None],signals['domestic'][pos],0.),take,
                    np.array(agent['beta']),'complete')
    return first,updated(z,after),orders,names


@lru_cache(7)
def panel(t):return led.panel(t)


def calendar(t,z,cut):
    flags,_=panel(t)
    y=training(t);counts=[]
    for s in (EARLY,TRAIN):
        a=state(t,s);ids=a['ix'][a['end']<cut]
        if not len(ids):return z,np.full(len(z['ix']),-1,int)
        counts.append((flags[ids]==1.).T@np.eye(z['p'].shape[-1])[y[ids]])
    events=np.stack(counts)
    total=events.sum(0)
    usable=(events.sum(-1)>0).all(0)&((total>0).sum(1)==1)
    if not usable.any():return z,np.full(len(z['ix']),-1,int)
    j=int(np.argmax(usable*total.sum(1)));n=int(total[j].sum());c=int(np.argmax(total[j]))
    ask=(z['pred']!=c).any(0);confirmed=ask&(flags[z['ix'],j]==1.)
    with_event=(z['p']+np.eye(z['p'].shape[-1])[c]*n)/(n+1.)
    return updated(z,np.where(confirmed[None,:,None],with_event,z['p'])),np.where(ask,j,-1)


@lru_cache(7)
def price_permit(t):
    return cc.permitted(t,AUTOMATIC,MODE)/cc.charges(t)


def exception(t,s,z,idx,cut):
    before=state(t,TRAIN)
    if not (before['end']<cut).any():return z,np.full(len(idx),-1,int)
    # The integer key avoids sharing a cached history with a different cutoff.
    with patch.object(cc,'limit',lambda *_:cut):
        h=cc.merit(t,int(cut),TRAIN,AUTOMATIC,MODE,METHOD)
    fee=cc.fee(h,cc.STYLE)*price_permit(t)
    info=sub.load_(t,s);j=sub.CHOSEN.index((AUTOMATIC,MODE))
    params=dict(mu=info['mu'][j][idx],beta=info['beta'][j])
    gain,move=sub.plan(z,info['c'],params,METHOD)
    choices=gain*fee[None]
    q=np.where(choices.max(1)>cc.EPS,choices.argmax(1),-1)
    response=sub.issued(t,s,AUTOMATIC,MODE)[idx]
    shift=sub.extract(response,move)
    use=cc.keep(h,response,shift,cc.QUEST)
    i=np.arange(len(idx));action=(q>=0)&use[i,q]
    p=cc.posterior_(z['p'],info['c'][q],np.where(action,shift[:,i,q],0.))
    return updated(z,p),q


def wave(t,s,idx):
    z=subset(state(t,s),idx)
    cut=int(z['times'].min())
    if t not in informative():return [z]*len(STAGES),np.full((4,len(idx)),-1,int),['','']
    first,second,requests,notes=route(t,s,z,idx,cut)
    third,lookup=calendar(t,second,cut)
    final,ask=exception(t,s,third,idx,cut)
    return [first,second,third,final],np.stack([*requests,lookup,ask]),notes


def expected(t):
    source=(
        (sem.TRIAL,'automated'),(value_follow.TRIAL,'complete'),(led.TRIAL,'calendar'),
        (value_stipulate.TRIAL,'global_strict'))
    return [pick(result(n,t,CLOSE),arm)for n,arm in source]


def audit(t):
    # No access to calibration outcomes. Reconcile with the previously frozen four-stage forecasts.
    z=state(t,CLOSE)
    test,q,names=wave(t,CLOSE,np.arange(len(z['ix'])))
    old=expected(t)
    summary=[]
    for j,(a,b)in enumerate(zip(test,old,strict=True)):
        err=np.max(abs(a['p']-b['p']),axis=(0,2))
        switched=(a['pred']!=b['pred']).any(0)
        # The follow trial inherits its first query's request field. Its second call is on a separate ledger.
        expected_dates=b['asked'][0].copy()
        if j==1:
            source=read(value_follow.TARGET/CLOSE/(t+'.json'))
            assert source['code']==sha(Path(value_follow.__file__))
            steps=source['decisions']['complete']['steps']
            expected_dates[:]=False
            for r in steps:
                assert str(z['ids'][r['i']])==r['id']and r['sent']==r['bill']
                expected_dates[r['i']]=r['bill']
        changes=((q[j]>=0)!=expected_dates)
        summary.append(dict(task=t,stage=STAGES[j],max_error=float(err.max()),different=int((err>EPSILON).sum()),
                decisions=int(switched.sum()),orders=int(changes.sum()),count=int((q[j]>=0).sum())))
    return summary


def check():
    for t in TASKS:
        results=audit(t)
        print(t,[(r['different'],r['decisions'],r['orders'],r['count'])for r in results],flush=True)

def inventory():
    return dict(seed=SEED,seeds=list(SEEDS),program=sha(Path(__file__)),stages=list(STAGES),unit=UNIT,
        raw=sha(SETUP),eligible=sha(STAMP),shelf=sha(qu.INDEX),minimum=MIN,
        previous=[sha(mark(k,CLOSE))for k in (sem.TRIAL,value_follow.TRIAL,led.TRIAL,value_stipulate.TRIAL)],
        backing=[sha(p)for s in (TRAIN,CLOSE)for p in (sub.mark(s),value_transfer.stamp(s))],
        modules=[sha(Path(m.__file__))for m in (value_transfer,value_relay,sem,rr,cf,value_follow,
             led,cc,sub,value_stipulate,qu)])


def generate(t):
    z=state(t,TRAIN);n=len(z['ix'])
    dates=z['times']
    decision=np.zeros((len(STAGES),*z['pred'].shape),int)
    forecast=np.zeros((len(STAGES),*z['p'].shape),float)
    requests=np.full((len(STAGES),n),-1,int)
    history_end=np.full(n,-1,np.int64)
    clocks=np.zeros(n,np.int64);steps=[];assigned=np.zeros(n,bool)
    for idx in cuts(z):
        prefix=dates[idx[0]]
        assert not assigned[idx].any()and np.all(dates[idx]>=prefix)
        keep=z['end']<prefix
        if keep.any():history_end[idx]=int(z['end'][keep].max())
        clocks[idx]=prefix
        estimates,orders,keys=wave(t,TRAIN,idx)
        for j,model in enumerate(estimates):
            forecast[j][:,idx]=model['p'];decision[j][:,idx]=model['pred']
        requests[:,idx]=orders
        assigned[idx]=True
        steps.append(dict(task=t,first=int(idx[0]),last=int(idx[-1]),cut=int(prefix),
             until=int(history_end[idx[0]]),available=int(keep.sum()),name=keys[0],extra=keys[1],
             **{k:int((q>=0).sum())for k,q in zip(STAGES,orders)}))
    assert assigned.all()and (history_end<clocks).all()and (clocks<=dates).all()
    for j in range(len(STAGES)):
        np.testing.assert_allclose(forecast[j].sum(-1),1.)
        np.testing.assert_array_equal(decision[j],posterior(z,forecast[j]))
        valid=requests[j]<0
        old=z['p']if j==0 else forecast[j-1]
        np.testing.assert_allclose(forecast[j][:,valid],old[:,valid],atol=EPSILON,rtol=0.)
    return dict(p=forecast,pred=decision,request=requests,ids=z['ids'],cut=clocks,end=history_end),steps


def prepare():
    tic=monotonic();cfg=inventory()
    if MATCHED.exists():
        for t in TASKS:ledger(t)
        return
    assert not (OUT/'frozen.json').exists()
    audits=[];steps=[];files={}
    for t in TASKS:
        f=ROOT/(t+'.json');q=f.with_suffix('.npz')
        if not f.exists():
            checks=audit(t)
            assert not any(r['different']or r['decisions']or r['orders']for r in checks),checks
            data,records=generate(t)
            if not q.exists():save_npz(q,**data)
            else:
                with np.load(q,allow_pickle=False)as x:
                    for k,v in data.items():np.testing.assert_array_equal(v,x[k])
            publish(f,dict(spec=cfg,file=sha(q),steps=records,audit=checks))
        a=read(f);assert a['spec']==cfg and sha(q)==a['file']
        files[t]=sha(f);audits+=a['audit'];steps+=a['steps']
        print(utc(),t,len(a['steps']),[sum(r[k]for r in a['steps'])for k in STAGES],round(monotonic()-tic,1),flush=True)
    publish(MATCHED,dict(spec=cfg,files=files,steps=table(MATCHED.with_suffix('.csv'),steps),
               check=table(ROOT/'reconciliation.csv',audits),seconds=monotonic()-tic,utc=utc()))


@lru_cache(7)
def ledger(t):
    a=read(MATCHED);f=ROOT/(t+'.json');p=f.with_suffix('.npz');m=read(f)
    assert a['spec']==m['spec']==inventory()and a['files'][t]==sha(f)and m['file']==sha(p)
    with np.load(p,allow_pickle=False)as x:d=dict(x)
    z=state(t,TRAIN)
    np.testing.assert_array_equal(z['ids'],d['ids'])
    assert np.all(d['end']<d['cut'])and np.all(d['cut']<=z['times'])
    return d


def entrance(t,s,stage=PRIMARY):
    if stage==PRIOR:return state(t,s)
    if s in PHASES:
        assert stage==PRIMARY
        return base(t,s,stage)
    assert s==TRAIN
    z=state(t,s);h=ledger(t)
    j=STAGES.index(stage)
    return z|dict(p=h['p'][j],pred=h['pred'][j])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--check-only',action='store_true')
    if p.parse_args().check_only:check()
    else:prepare()
