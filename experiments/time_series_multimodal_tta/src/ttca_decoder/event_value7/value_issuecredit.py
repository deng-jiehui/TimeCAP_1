"""Credit settlement-bound searches on later, previously unseen practice dates. Keep explicit abstentions."""
from value_issueoffers import (SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,ArgumentParser,table,
    utc,monotonic,lru_cache,Counter,defaultdict,save_npz,EARLY,TRAIN,CLOSE,PHASES,FITSTAGES,informative,
    state,indices,ENOUGH,MAXIMUM,TOL,EPSILON,UNIT,PRIOR,PRIMARY,CLOUD,ROUTES,base,metadata,NOW,DELAYED,
    DELAYS,CLOCK,ROOT,SETTLE,CURRENT,CHANGE,FIELDS,ALLOWED,address,book,path,records,FINAL,plan,
    FACT,HIDE,FLIP,UPDATED,BLIND,REVERSE,CUE,PARENT,SECOND,receipt,READY,IDLE,cutoff,CARDS,ANSWERS,
    registry,marker,judgments,returns,centered,ASK,NEWEST,DENSE,CONDITIONAL,order,bank,correct,passage,
    score,value,coefficient,AUTO,ADMIT,OPEN,CONFIRM,ORIGINAL,RULES,LANGUAGE,LOTS,MAIN,context,allowed,
    select,match,directions,automatic,current,config)
from value_pairupdate import memory
from value_linecredit import bids,LEARN as PURCHASE,FIX,possible
from value_backcast import moved
from value_trials import strict,absent
from value_panel import posterior
import value_issuename,value_issueoffers,value_linecredit,value_purchases,value_presspolicy

LOCK=LOTS/'training.json'
SELECTABLE=(FACT,FACT+CUE,UPDATED,MAIN)
BOUND=ADMIT
ISSUER='publisher'
MANUAL=(ISSUER,)
ALGORITHMS=AUTO+MANUAL
VIEWS=(CURRENT,CHANGE)


def polar(p,step):
    # Whether the update strengthens the originally most probable class.
    return np.sign(step[np.arange(len(step)),p.mean(0).argmax(-1)])


def evidence(b,view,mask):
    assert b['s']in FITSTAGES
    d=b['d'];i=b['pos'];ix=b['ix'][i]
    use=mask[i]&d['served'][i]&b['active']
    step=d[view];p=b['z']['p'][:,ix]
    diff=moved(p,step[None])-p
    x=np.eye(p.shape[-1])[b['y'][i]][None]-p
    signal=np.sum(x*diff,axis=-1).mean(0)
    noise=np.sum(diff**2,axis=-1).mean(0)
    sign=polar(p,step);out={}
    for h in registry()[0][b['task']]:
        keep=use&(d['identity']==h)&(np.max(abs(step),axis=1)>TOL)
        assert len(set(i[keep]))==keep.sum()
        for side in (-1.,1.):
            seen=keep&(sign==side)
            out[h,side]=(int(seen.sum()),float(signal[seen].sum()),float(noise[seen].sum()))
    return out


def scales(a,b,paid):
    # One adjustment for a given publication and response rule across all search methods.
    output={};rows=[]
    for view in FIELDS:
        x=evidence(a,view,a['d']['served']);y=evidence(b,view,paid)
        output[view]={}
        for h in registry()[0][a['task']]:
            alpha=[]
            for sign in (-1.,1.):
                terms=[z[h,sign]for z in (x,y)]
                n=sum(v[0]for v in terms)
                factor=coefficient([v[1:]for v in terms])if n>=ENOUGH else 0.
                alpha.append(factor)
                rows.append(dict(task=a['task'],issuer=h,view=view,direction=sign,n=n,factor=factor))
            output[view][h]=alpha
    return output,rows


def reconcile(z,where,step,alpha):
    p=z['p'][:,where]
    side=polar(p,step)
    u=np.where(side>0.,alpha[:,1],np.where(side<0.,alpha[:,0],0.))
    v=correct(p,step,u)
    pred=(z['off'][:,where]+z['slope'][:,where]*v).argmax(-1)
    return v,pred


def offer(b,view,idx,scale):
    seen=idx>=0
    assert np.array_equal(b['pos'][idx[seen]],np.flatnonzero(seen))
    assert b['active'][idx[seen]].all()
    x=passage(b['d'][view],idx)
    alpha=np.zeros((len(idx),2))
    for j in np.flatnonzero(seen):alpha[j]=scale[view][b['d']['identity'][idx[j]]]
    return x,alpha


def feedback(b,view,idx,scale):
    z=b['z'];chosen=b['ix']
    x,alpha=offer(b,view,idx,scale)
    p,classes=reconcile(z,chosen,x,alpha)
    g,n=score(b,classes,p)
    change=(p!=z['p'][:,chosen]).any((0,2))
    assert np.all(~change|(idx>=0))
    return dict(brier=g,net=n,active=change,seen=idx>=0,index=idx)


def quote(f,mask):
    g=f['brier'][mask];n=f['net'][mask];a=f['active'][mask]
    first,raw=value(g[:,None],n[:,None],a[:,None],np.ones((1,len(g))))
    return dict(n=len(g),hits=int(f['seen'][mask].sum()),changes=int(a.sum()),gain=float(g.sum()),
         net=float(n.sum()),price=float(first[0,0]),raw=float(raw[0,0]))


def base_offers(b):
    for h in sorted(registry()[0][b['task']]):
        present=b['active']&(b['d']['identity']==h)
        yield h,select(b,np.zeros(len(present)),present)


def variants(b,g,v):
    # Same genuine offers with true, hidden and inverted supervision.
    for arm,row in automatic(b,v).items():yield arm,'',row
    for arm in LANGUAGE:
        topic=plan()[b['task']][g][arm]
        for rule in RULES:
            if rule!=BOUND and arm not in SELECTABLE:continue
            yield arm,rule,match(b,topic,rule)


def task(t):
    z=state(t,TRAIN)
    when,paid,eval_=cutoff(t)
    a=context(t,EARLY);b=context(t,TRAIN);ix=b['ix'][eval_]
    assert max(a['z']['end'][a['ix']])<min(b['d']['clocks'])
    assert max(z['end'][b['ix'][paid]])<when<=min(b['d']['clocks'][eval_])
    assert max(z['end'][ix])<min(base(t,CLOSE,PRIOR)['times'])
    adjustment,audit=scales(a,b,paid)
    summary=[];reports=[];vectors=[];details=[]
    def price(group,v,slot,arm,rule,idx,issuer=''):
        data=feedback(b,v,idx,adjustment);totals=quote(data,eval_)
        summary.append(dict(task=t,key=group,view=v,section=slot,arm=arm,rule=rule,issuer=issuer,**totals))
        reports.append({k:q[eval_]for k,q in data.items()})
    for v in VIEWS:
        for h,offer_ in base_offers(b):price('',v,-1,ISSUER,'',offer_,h)
    for group,r in memory()[t].items():
        idx=len(vectors)
        # Outcomes with a single measurement have exactly the same local and global labels.
        view=CURRENT if r['view']=='new'else CHANGE
        vec=directions(a,b,paid,view,r['category']);vectors.append(vec)
        details.append(dict(key=group,view=view,category=r['category']))
        for arm,rule,ids in variants(b,group,vec):price(group,view,idx,arm,rule,ids)
    report={k:np.stack([q[k]for q in reports],axis=1)for k in reports[0]}
    tensor=dict(ix=ix,p=z['p'][:,ix].mean(0),vec=np.stack(vectors),**report)
    return dict(scale=adjustment,groups=details,rules=audit,rows=summary),tensor


def spec():
    return config()|dict(train=sha(Path(__file__)),agent=list(SELECTABLE),benchmarks=list(ALGORITHMS),
         target=BOUND,minimum=ENOUGH,code=[sha(Path(m.__file__))for m in
         (value_issueoffers,value_issuename,value_linecredit,value_purchases,value_presspolicy)])


@lru_cache(7)
def prior(t):
    h=read(LOCK)
    assert h['spec']==spec()
    if not registry()[0][t]:
        assert t not in h['files']
        return dict(rows=[],scale={},groups=[]),{}
    f=LOTS/(t+'.json')
    dest=f.with_suffix('.npz')
    assert sha(f)==h['files'][t]
    a=read(f)
    assert a['spec']==h['spec']and a['archive']==sha(dest)
    with np.load(dest,allow_pickle=False)as d:return a,dict(d)


def run():
    tic=monotonic();cfg=spec()
    if LOCK.exists():
        for t in TASKS:prior(t)
        return
    rows=[];files={};audit=[]
    for t,series in registry()[0].items():
        if not series:continue
        f=LOTS/(t+'.json');dest=f.with_suffix('.npz')
        if not f.exists():
            meta,d=task(t)
            if not dest.exists():save_npz(dest,**d)
            else:
                with np.load(dest,allow_pickle=False)as z:
                    for k,v in d.items():np.testing.assert_array_equal(v,z[k])
            publish(f,dict(spec=cfg,archive=sha(dest),**meta))
        r=read(f)
        assert r['spec']==cfg and r['archive']==sha(dest)
        rows+=r['rows'];audit+=r['rules'];files[t]=sha(f)
        print(utc(),t,len(r['rows']),sum(q['price']>0 for q in r['rows']),round(monotonic()-tic,1),flush=True)
    publish(LOCK,dict(spec=cfg,files=files,report=table(LOCK.with_suffix('.csv'),rows),
        scales=table(LOTS/'scales.csv',audit),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.parse_args();run()
