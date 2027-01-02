"""Paired reader ablations on all assigned training-calibration dates.
No label is needed to order, supply, or reconcile receipts.
"""
from value_counterretain import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,
    PAPER,CLOCKS,ZONE,KEEP,fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,HOME,PREVIOUS,POLICIES,STANDARD,items,EXTEND,
    batches,subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE,TOL,ENOUGH,accepted,
    BIN,SHEET,LEDGER,AUTO,MACHINE,BEFORE,ANY,TERM,QUERY,PAIR,MANUAL,SIDES,SUBJECTS,DIRECT,INTERESTS,
    sheet,history,update,PRIMARY,PRIOR,CLOUD,BENCH,AUTOREPORT,COMP,ALWAYS,REDACT,DELAY,
    starting,state,possible,prediction,strict,absent,mark,freeze,metadata,review_calibration,evaluate,reserve,
    correct,posterior,read_value,TRIAL,DEST,TOP,PAIRWISE,LEAD,FORCED,FLAT,MATCH,CONTROL,UNEVEN,
    NOACTION,REPLAY,CHECK,BUYS,SUPPORT,GUIDE,EQUAL,REF,questions,details,direction,manifest,
    reserve_all,ordered)
from value_trials import result,pick
import value_counterretain,value_counterboard,value_incrementcontrol,value_pressreader,value_trials


def return_values(t,s,lag):
    z=prior(t,s)
    n=len(z['ids'])
    if t not in eligible():
        m=np.zeros((n,0),int)
        return dict(x=np.zeros((n,0,z['p'].shape[-1])),seen=m.astype(bool),known=m,
              ready=m.astype(bool),bill=m,latest=m)
    book=sheet()[t];rules=book['ids']
    old=combine(t)
    assert old['end'].max()<min(z['times'])
    names,archive=items(t,lag)
    assert digest(names)==book['names']
    # Delay only the new release. Old reference distributions, prices and acceptance stay fixed.
    ix=z['ix']
    u=update(old['p'].mean(0),old['y'],items(t)[1][old['ix']],z['p'].mean(0),archive[ix],rules)
    descriptors,entries=fields(t,lag)
    price={r['kind']:j for j,r in enumerate(descriptors)}
    pos=[price[r['kind']]for r in rules]
    bill=entries['bill'][ix][:,pos]
    # The cost and latest timestamp refer to the same service bundle, including the other available periods.
    groups={}
    for k,j in price.items():
        jj=[i for i,r in enumerate(descriptors)if r['kind']==k]
        groups[k]=entries['at'][ix][:,jj].max(1)
    latest=np.column_stack([groups[r['kind']]for r in rules])
    assert np.all(latest<z['times'][:,None])and np.all(bill[u['known']>0]>0)
    assert not (u['hit']&(u['known']!=2)).any()and not np.any(u['shift'][~u['hit']])
    return dict(x=u['shift'],seen=u['known']==2,known=u['known'],ready=u['hit'],bill=bill,latest=latest)


def seen(q,g,name):
    i=np.flatnonzero(q>=0)
    mask=np.zeros(len(q),g[name].dtype)
    mask[i]=g[name][i,q[i]]
    return mask


def deliver(z,q,x,hit,a,mode):
    valid=q>=0
    assert not np.any(hit&~valid)and not np.any(x[~hit])
    sign=direction(z['p'].mean(0),x,mode)
    active=np.max(np.abs(x),axis=1)>TOL
    coef=np.zeros((len(q),2))
    coef[valid]=a[q[valid]]
    w=np.where(sign>0,coef[:,1],np.where(sign<0,coef[:,0],0.))
    assert (w>=0.).all()and (w<=1.).all()
    p=correct(z['p'],x,w)
    pred=posterior(z,p)
    def rep(v):return np.broadcast_to(v,pred.shape).copy()
    out=dict(p=p,pred=pred,request=rep(q),asked=rep(valid),observed=rep(hit),step=np.max(abs(p-z['p']),axis=-1))
    strict(z,out)
    return out,dict(active=active,sign=sign,w=w)


def probe(z,q,g,a,mode,option,limit=None):
    # For an extra delivery control truncate incomplete pairs to no response on both sides.
    hit,x=read_value(q,g,REDACT if option==REDACT else TRUE)
    if limit is None:limit=np.ones(len(q),bool)
    allowed=hit&limit
    x=np.where(allowed[:,None],x,0.)
    coef=np.ones_like(a)if option==ALWAYS else a
    u,audit=deliver(z,q,x,allowed,coef,mode)
    if mode==TOP and limit.all():
        standard,_=prediction(z,q,g,a,option if option in (ALWAYS,REDACT)else TRUE)
        for key in u:np.testing.assert_array_equal(u[key],standard[key])
    use=(u['step']>0).any(0)
    vote=(u['pred']!=z['pred']).any(0)
    available=seen(q,g,'ready')&allowed
    active=audit['active']
    assert np.all(~active|available)
    assert not np.any(use&~active)and not np.any(vote&~use)
    covered=(q>=0)
    changes=dict(untaken=~covered,failed=covered&~hit,withheld=hit&~allowed,
          flat=allowed&~available,no_signal=available&~active,unpriced=active&(audit['sign']==0),
          rejected=active&(audit['sign']!=0)&~use,modified=use)
    assert np.all(np.stack(list(changes.values())).sum(0)==1)
    trace=dict(q=q,seen=allowed,hits=seen(q,g,'known'),cost=seen(q,g,'bill'),latest=seen(q,g,'latest'),
        **changes,flip=vote,**audit)
    summary=dict(n=len(q),paid=int(covered.sum()),completed=int(allowed.sum()),words=int(2*covered.sum()),
            scans=int(trace['cost'].sum()),got=int(trace['hits'].sum()),flip=int(vote.sum()),
            **{k:int(v.sum())for k,v in changes.items()})
    return u,summary,trace

def stamp(s):
    return dict(code=sha(Path(__file__)),plans=sha(manifest(s)),model=TRIAL,stage=s,
        seed=SEED,seeds=list(SEEDS),modes=list(CHECK),direct=list(SUPPORT),primary=questions(),
        auxiliary=details(),input=[sha(EXTEND/str(g)/'complete.json')for g in CLOCKS],
        modules=[sha(Path(v.__file__))for v in (value_counterretain,value_counterboard,
          value_incrementcontrol,value_pressreader,value_trials)])


def assemble(t,s):
    z=prior(t,s)
    data=starting(t,s)
    facts={k:return_values(t,s,k)for k in CLOCKS}
    rules={k:ordered(t,s,k)for k in CHECK}
    rows=[];cache={}
    for rule,other in ((PAIRWISE,TOP),(TOP,PAIRWISE)):
        a=rules[rule]
        q=a[TRUE]
        normal=facts[0]
        both=seen(q,normal,'seen')&seen(a[PAIR],normal,'seen')
        all_=both&seen(a[QUERY],normal,'seen')&seen(a[TERM],normal,'seen')
        arms=(*SUPPORT,EQUAL,REF)if rule==PAIRWISE else SUPPORT
        for name in arms:
            key=name if rule==PAIRWISE else name+LEAD
            assert key not in data
            mode=other if name==NOACTION else rule
            order=a[name]if name in BUYS else (a[PAIR]if name==REF else q)
            if name==REPLAY:order=rules[other][TRUE]
            frac=rules[mode]['a']
            option=ALWAYS if name==FLAT else name
            selected=facts[HOUR]if name==DELAY else normal
            keep=both if name in (EQUAL,REF)else all_ if name==UNEVEN else None
            outcome,summary,trace=probe(z,order,selected,frac,mode,option,keep)
            data[key]=outcome
            rows.append(dict(task=t,arm=key,**summary));cache[key]=trace
            if name==REDACT:
                np.testing.assert_array_equal(outcome['p'],z['p'])
                np.testing.assert_array_equal(outcome['pred'],z['pred'])
        ref=TRUE if rule==PAIRWISE else TRUE+LEAD
        for key in (*SIDES[:-1],ALWAYS,REDACT,UNEVEN,NOACTION):
            label=key if rule==PAIRWISE else key+LEAD
            for col in ('untaken','cost'):
                np.testing.assert_array_equal(cache[label][col],cache[ref][col])
    for col in ('cost','untaken','seen'):
        np.testing.assert_array_equal(cache[EQUAL][col],cache[REF][col])
    for name,other in ((REPLAY,NOACTION+LEAD),(REPLAY+LEAD,NOACTION)):
        for k in data[name]:np.testing.assert_array_equal(data[name][k],data[other][k])
    if z['p'].shape[-1]==2:
        for k in SUPPORT:
            for h in ('p','pred','request'):
                np.testing.assert_array_equal(data[k][h],data[k+LEAD][h])
    p=DEST/s/(t+'_log.json')
    if not p.exists():
        write_file(p.with_suffix('.npz'),dict(arms=list(cache),ids=z['ids'],
             **{k:np.stack([v[k]for v in cache.values()])for k in cache[TRUE]}))
        publish(p,dict(spec=stamp(s),hash=sha(p.with_suffix('.npz')),data=rows))
    assert read(p)['data']==rows
    return data


def run(s):
    if s=='contrast':evaluate(TRIAL,'primary',questions());return
    if s=='explain':evaluate(TRIAL,'secondary',details());return
    tic=monotonic();reserve_all(s)
    cfg=stamp(s)
    freeze(TRIAL,s,cfg,assemble,False)
    f=DEST/s/'account.json'
    proofs={};all_=[]
    for t in TASKS:
        p=DEST/s/(t+'_log.json')
        a=read(p)
        assert a['spec']==cfg and a['hash']==sha(p.with_suffix('.npz'))
        proofs[t]=sha(p);all_.extend(a['data'])
    if not f.exists():
        publish(f,dict(files=proofs,output=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),all_),
             utc=utc(),seconds=monotonic()-tic))
    d=read(f)
    assert d['output']==sha(mark(TRIAL,s))and d['files']==proofs and d['table']==sha(f.with_suffix('.csv'))
    print(utc(),len(all_),d['seconds'])
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=(CLOSE,'review','contrast','explain'))
    run(p.parse_args().job)
