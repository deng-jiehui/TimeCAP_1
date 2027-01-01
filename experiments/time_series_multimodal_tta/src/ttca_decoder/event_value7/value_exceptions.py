"""Select one check without seeing its answer. Abstain when even a confirmed event has no decision value."""
from value_findings import (SEED,SEEDS,TASKS,BASE,OUT,Path,sha,read,publish,table,digest,Counter,ArgumentParser,
        utc,monotonic,lru_cache,np,NUMERIC,LEXICAL,PLANNED,VIEWS,available,decode,canonical,fpath,MODES,EPS,
        SPEC,receipt,DEPLOY)
from value_scrutiny import (proposals,judgments,file as judgment,ROOT,COUNT,nominate)
from value_contracts import (condition,posterior,absent,strict,freeze,review_calibration,priors)
from value_trials import mark,pick,result
from value_predicates import match
import value_findings,value_scrutiny,value_contracts

TRIAL='exceptions'
H=64.
CHOICES=('agent','auto','unanimous','soft','reading','phrase','scheduled','calendar_free','shortlist')
SUBSETS=('agent','auto','calendar_free')
WRITES=('raw','belief','every','past','paired','blocked','flat')


def priced(z,deltas,prob):
    """Under the proposed response, compute the benefit of the best decision over the old decision."""
    p=z['p']
    out=np.zeros((p.shape[1],len(prob)))
    proper=out.copy()
    for a in range(0,len(prob),512):
        cols=slice(a,a+512)
        change=deltas[cols]
        if not np.any(change):continue
        baseline=np.broadcast_to(p[:,:,None,:],(*p.shape[:2],len(change),p.shape[2]))
        q=condition(baseline,change,1.)
        value=H*(z['off'][:,:,None,:]+z['slope'][:,:,None,:]*q)
        before=np.take_along_axis(value,z['pred'][:,:,None,None],axis=-1)[...,0]
        excess=(value.max(-1)-before).mean(0)
        out[:,cols]=prob[cols]*excess
        proper[:,cols]=prob[cols]*.5*np.square(q-baseline).sum(-1).mean(0)
    assert np.min(out)>-EPS and np.all(np.isfinite(out))
    out[out<EPS]=0.
    return out,proper


def candidates(t,s,defs,policy,model,proposal=None):
    if proposal is None:proposal=proposals(t,s)
    idx=np.array([row['j']for row in proposal],int)
    if policy in ('agent','unanimous','soft','calendar_free'):
        data=judgments(s)[t]
        field='mutual'if policy=='unanimous'else 'accept'
        idx=np.asarray([j for j in idx if data[j][field]and
                          (policy!='calendar_free'or defs[j][0]!=PLANNED)],int)
    elif policy=='shortlist':pass
    else:
        idx=np.array([j for j,d in enumerate(defs)if (d[0]==policy or policy=='auto')and
                      model['strength'][j]>0.],int)
    return idx


def summarize(t,s,z,defs,policy='agent',version='screened'):
    model=decode(t,s,version)
    cols=candidates(t,s,defs,policy,model)
    d=model['shift'][cols].copy()
    if policy=='soft':
        ratings=judgments(s)[t]
        d*=np.asarray([ratings[j]['judged'][0]for j in cols])[:,None]
    probability=model['prob'][cols]
    return dict(z=z,defs=defs,cols=cols,shift=d,prob=probability,raw=model['raw'][cols],
                proportion=model['strength'][cols])


def choice(ctx,mode='main'):
    z=ctx['z'];n=len(z['ids'])
    if not len(ctx['cols']):return np.full(n,-1,int),np.zeros(n,bool)
    if 'price'not in ctx:ctx['price'],ctx['value']=priced(z,ctx['shift'],ctx['prob'])
    rank=ctx['price']
    if mode=='belief':rank=ctx['value']
    if mode=='flat':
        rank=np.broadcast_to(ctx['proportion'],rank.shape)
    best=rank.argmax(-1)
    ask=rank.max(-1)>EPS
    passive=~ask
    if passive.any():best[passive]=ctx['value'][passive].argmax(-1)
    return best,ask


def act(ctx,flags,plan=None,mode='main'):
    index,ask=choice(ctx,mode)if plan is None else plan
    z=ctx['z'];baseline=absent(z)
    n=len(index);i=np.arange(n)
    if not len(ctx['cols']):
        assert not ask.any()
        return baseline
    assert (index>=0).all()
    if mode=='every':ask=index>=0
    col=ctx['cols'][index]
    signal=ctx['raw'if mode=='raw'else 'shift'][index]
    seen=ask&flags[i,col]
    keep=seen.copy()
    if mode=='blocked':keep[:]=False
    if mode in ('past','paired'):
        old=priors(z)
        if mode=='paired':keep&=(old>=0)&flags[old,col]
        else:
            # Same question and clock schedule, prior version only. Never borrow a newly available hit.
            seen=ask&(old>=0)&flags[old,col]
            keep=seen.copy()
    step=keep.astype(float)
    p=condition(z['p'],signal,step)
    repeat=lambda a:np.broadcast_to(a,z['pred'].shape).copy()
    item=dict(p=p,pred=posterior(z,p),request=repeat(np.where(ask,col,-1)),asked=repeat(ask),
            observed=repeat(seen),step=repeat(step)*np.any(p!=z['p'],axis=-1))
    strict(z,item)
    return item


def clock(ctx,ref):
    col,chosen=choice(ctx)
    desired=ref['request'][0]>=0
    assert not desired.any()or len(ctx['cols'])
    return col,desired


def suite(t,s):
    z,defs,flags,_=available(t,s)
    out={'routine':absent(z)}
    automatic=summarize(t,s,z,defs,'auto')
    for style in CHOICES:
        ctx=automatic if style=='auto'else summarize(t,s,z,defs,style)
        out[style]=act(ctx,flags)
        if style in SUBSETS:
            for mode in WRITES:
                out[style+'_'+mode]=act(ctx,flags,mode=mode)
            out[style+'_time_auto']=act(automatic,flags,clock(automatic,out[style]))
    for v in MODES[1:]:
        ctx=summarize(t,s,z,defs,'auto',v)
        out[v+'_auto']=act(ctx,flags)
    return out


def verify(t,s,arms):
    dest=mark(TRIAL,s).parent/(t+'.proofs.json')
    f=mark(TRIAL,s)
    runs=result(TRIAL,t,s)
    cfg=dict(record=sha(f),code=sha(Path(__file__)),arms=list(arms))
    if dest.exists():
        r=read(dest);assert r['cfg']==cfg
        return r['stats']
    z,defs,flags,_=available(t,s)
    checked={};stats={}
    for arm in arms:
        v=pick(runs,arm)
        query=v['request'][0]
        found=Counter();paid=Counter()
        for i in np.flatnonzero(query>=0):
            j=query[i];rule=defs[j];k=str(i)+'/'+str(j)
            if k not in checked:
                document=match(z,i,rule)
                assert flags[i,j]==(document is not None)
                checked[k]=document
            assert v['observed'][0,i]==flags[i,j]
            paid[rule[0]]+=1
            if flags[i,j]:found[canonical(rule)]+=1
        stats[arm]=dict(cost=dict(paid),hits=sum(found.values()),changed=int(np.any(v['pred']!=z['pred'],axis=0).sum()),
                        frequent=found.most_common(5))
    publish(dest,dict(cfg=cfg,checked=checked,stats=stats,utc=utc()))
    return stats


def config(s):
    return dict(parent=[sha(Path(x.__file__))for x in (value_findings,value_scrutiny,value_contracts)],
                 editor=sha(judgment(s)),questions=[sha(fpath(t,s))for t in TASKS],
                 proofs=[sha(receipt(t,s))for t in TASKS],code=sha(Path(__file__)),seed=SEED)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    a=p.parse_args()
    s=a.stage
    freeze(TRIAL,s,config(s),suite,restrict=False)
    for t in TASKS:
        print(utc(),t,verify(t,s,('agent','auto','agent_time_auto','agent_every','calendar_free'))['agent'])
    if s=='cal':review_calibration(TRIAL)
