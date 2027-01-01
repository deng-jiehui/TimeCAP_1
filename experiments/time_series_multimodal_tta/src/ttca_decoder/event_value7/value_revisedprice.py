"""Is the earlier loss feedback sufficient to change useful decisions? Reuse every first lookup."""
from value_relearning import (SEED,SEEDS,TASKS,BASE,ROOT,OUT,Path,sha,read,publish,table,digest,Counter,np,
    monotonic,utc,lru_cache,ArgumentParser,topics,DEPLOY,slot,token,VERSION,opinions,record_ids,newest,effects,
    training,mark,pick,result,limit,context,policy,phases,EPS,PERIODS,prices,semantic,PARENT,log,credit,history,
    SPEC,description,permission,SOURCE,TARGET,TREATMENT,outputs,answers,responses,config)
from value_reroute import (absent,strict,execute,freeze,review_calibration,plan)
import value_relearning,value_timecredit,value_reroute

TRIAL='relearn'
RULES=('replicated','chronology','local','direction','proper','surplus')
FILTERS=(*TREATMENT,'vector','blind','previous')
STANCE=('hard','soft','agreement','correction')


def score(t,s,mode):
    if mode=='replicated':return policy(t,s,'auto')
    if mode=='chronology':return policy(t,s,'auto')*(credit(t,s,'full')[1]>0)
    if mode=='local':return policy(t,s,'simple')
    if mode=='direction':return credit(t,s,'full')[1]
    if mode=='proper':return policy(t,s,'no_f1')
    if mode=='surplus':return credit(t,s,'surplus')[1]
    raise KeyError(mode)


def weight(t,s,variant,stance):
    a=permission(t,s)
    if variant in ('blind','vector'):return a[variant]
    if variant=='previous':return a['language']
    prob=outputs(s)[t][variant]
    value=prob.mean(1)
    if stance=='soft':return value
    if stance=='agreement':return np.where(prob.min(1)>.5,value,0.)
    if stance=='hard':return np.where(value>.5,value,0.)
    if stance=='correction':
        return a['vector']*np.exp(value-outputs(s)[t]['prior'].mean(1))
    raise KeyError(stance)


def suite(t,s):
    frozen=result(PARENT,t,s)
    ctx=context(t,s)
    z=ctx['z']
    out={k:pick(frozen,k)for k in ('routine','automated','agent')}
    log_={}
    masks=np.array([x['eligible']for x in responses(t,s)['valid']])
    for k in RULES:
        basis=score(t,s,k)*masks
        for name in FILTERS:
            for mode in STANCE if name in TREATMENT else ('hard',):
                label='_'.join((k,name,mode))
                if k=='replicated'and mode=='hard':label=name
                multiplier=weight(t,s,name,mode)
                price=basis*multiplier
                joint=np.broadcast_to(price,(len(z['ids']),len(price)))
                ctx['scores'][label]=joint
                route=plan(t,s,z,joint)
                out[label]=execute(ctx,label,route)
                best=int(np.argmax(price))
                log_[label]=dict(address=topics(t,s)[best]['key']if price[best]>0. else None,
                        offers=int(np.sum(price>0)),cost=int(route[1].sum()),rule=k,order=name,mode=mode)
                if k=='replicated'and name in TREATMENT and mode=='hard':
                    for how in ('subject','headline','experienced','explore','evolve'):
                        out[label+'_'+how]=execute(ctx,label,route,how=how)
                    for how in ('past','paired','mean','ignore'):
                        out[label+'_'+how]=execute(ctx,label,route,mode=how)
                    out[label+'_always']=execute(ctx,label,plan(t,s,z,joint,'always'))
                    value=prices(t,s)['automated']
                    choice=np.full(len(z['ids']),int(np.argmax(value)))
                    ctx['scores']['matched']=np.broadcast_to(value,(len(z['ids']),len(value)))
                    out[label+'_matched']=execute(ctx,'matched',(choice,route[1]))
    f=TARGET/s/(t+'.choice.json')
    info=dict(plan=log_,program=sha(Path(__file__)),feedback=sha(answers(s)))
    if f.is_file():assert read(f)==info
    else:publish(f,info)
    return out


def summary(s):
    rows=[]
    for t in TASKS:
        x=outputs(s)[t]
        old=opinions(s)[t]
        v=policy(t,s,'auto')
        for j,topic in enumerate(topics(t,s)):
            entry=dict(task=t,subject=topic['key'][1],title=topic['title'],price=float(v[j]),
                 previous=int(old[j]['related']))
            for k,m in x.items():
                entry[k]=float(m[j].mean())
                entry[k+'_agree']=int((m[j]>.5).all())
            rows.append(entry)
    p=TARGET/s/'change.json'
    if not p.is_file():publish(p,dict(inputs=sha(answers(s)),file=table(p.with_suffix('.csv'),rows),count=len(rows)))
    assert read(p)['inputs']==sha(answers(s)) and read(p)['file']==sha(p.with_suffix('.csv'))


def settings(s):
    return dict(model=config(s),answers=sha(answers(s)),predecessor=sha(mark(SOURCE,s)),
            rules=list(RULES),agents=list(FILTERS),selection=list(STANCE),seed=SEED,
            programs=[sha(Path(m.__file__))for m in (value_relearning,value_timecredit,value_reroute)]+[sha(Path(__file__))])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    summary(s)
    freeze(TRIAL,s,settings(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
