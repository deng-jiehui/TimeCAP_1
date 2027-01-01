"""Two stages of the same decision. Infer the value of a question first, then price its one actual observation."""
from value_appear import (SEEDS,SEED,OUT,AREA,EPS,np,sha,Path,read,report,TASKS,BASE,strict,condition,
            revision,posterior,training,metrics,brier,panel,focus,ArgumentParser,defaultdict,Counter,utc,monotonic,
            KINDS,EXTRA,PARTS,lru_cache,publish,table)
from value_consequence import features,similarity
from value_editions import priors
from value_last import limit,phases
from value_contest import FIXED,GENERATED,BOTH
from value_trials import absent,freeze,review_calibration
from value_data import SETUP
import value_appear,value_consequence

HOME=AREA/'surplus'
SPEC='contest'
ACTIONS=('hold','partial','adopt')
RATES=(0.,.5,1.)
DECAY=1.
SIGNAL=2.
TYPES=('direct','paid','increment')
DEPLOY=('cal','review')
IDS=('heading','automatic','evidence','ask','probe','attach')
CORE='contrast'
FLEX=('static','auto','phrase','open')


def eligible(defs):
    return np.asarray([i for i,r in enumerate(defs)if r['goal']>=0 or r['arm']in EXTRA],int)


def family(defs):
    return [r['arm']for r in defs]


def indices(defs,mode):
    if mode=='auto':modes=FIXED+('history','target','public')
    elif mode=='phrase':modes=GENERATED+('initial','different')
    elif mode=='open':modes=BOTH+EXTRA
    elif mode=='static':modes=('target','history','public')
    else:modes=(mode,)
    choices=np.array([i for i,d in enumerate(defs)if d['mode']in modes],int)
    if not len(choices):
        # Only when training has produced no appropriate subject, without inspecting today's index.
        choices=np.array([family(defs).index('initial'if mode in GENERATED else 'target')])
    return choices


def delivered(z,a,defs,rule):
    """Return log-odds movements for all historical counterfactuals. Only one is used on deployment."""
    p=z['p']
    raw=a[rule]
    n,m,k=raw.shape
    result=np.zeros((len(p),n,m,k))
    for j,r in enumerate(defs):
        d=raw[:,j]
        f=r['decision']
        signal=focus(d,p,f)if f>=0 else d
        result[:,:,j]=np.where(a['allowed'][:,j,None],signal,0.)
    return revision(p[:,:,None],result,1.)


def gains(p,y,d):
    """Incremental proper score in each of three base histories, averaged only after differencing."""
    zero=brier(p,y)
    vals=[np.zeros(d.shape[1:3])]
    for rate in RATES[1:]:
        new=condition(np.broadcast_to(p[:,:,None],d.shape),d,rate)
        vals.append((zero[...,None]-brier(new,y[:,None])).mean(0))
    return np.stack(vals,-1)


def payments(z,a,signal,y):
    p=z['p']
    direct=gains(p,y,signal)
    old=priors(z)
    prev=np.maximum(old,0)
    duplicate=a['passage']==a['passage'][prev]
    paired=(old>=0)[:,None]&a['allowed']&a['allowed'][prev]&~duplicate
    past=gains(p,y,signal[:,prev])
    base=np.where(paired[...,None],past,0.)
    # Never reward repeated paragraphs as fresh evidence. Action zero has exactly zero reward.
    incremental=np.where(duplicate[...,None]&(old[:,None,None]>=0),0.,direct-base)
    mixed=np.minimum(direct,incremental)
    assert (mixed[...,0]==0).all()
    return dict(direct=direct,paid=mixed,increment=incremental)


@lru_cache(18)
def archive(t,stage,rule):
    assert stage in ('fit','cal')
    z,a,defs=panel(t,stage)
    p=delivered(z,a,defs,rule)
    y=training(t)[z['ix']]
    return dict(**payments(z,a,p,y),y=y,positions=z['ids'],end=z['end'],state=features(z),
             signal=p.mean(0),allowed=a['allowed'],names=family(defs))


def history(t,stage,rule,defs,uid):
    last=limit(t,stage)
    keys=[d['arm']for d in defs if d['goal']>=0 or d['arm']in EXTRA]
    parts=defaultdict(list)
    for s in phases(stage):
        h=archive(t,s,rule)
        j=[h['names'].index(x)for x in keys]
        pos=np.flatnonzero(h['end']<last)
        for k in ('end','positions','state'):parts[k].append(h[k][pos])
        for k in (*TYPES,'allowed','signal'):parts[k].append(h[k][pos][:,j])
    hist={k:np.concatenate(v,axis=0)for k,v in parts.items()}
    assert hist['end'].max()<last and len(set(hist['positions']))==len(hist['positions'])
    assert not set(hist['positions'])&set(uid)
    return hist,keys


def support(w,y):
    den=16.+w.sum(1)
    return w@y/den[:,None]


def predict(t,stage,rule=CORE,reward='direct',flat=False,shuffle=False):
    z,a,defs=panel(t,stage)
    h,keys=history(t,stage,rule,defs,z['ids'])
    k=features(z)
    n,m=a['actual'].shape
    w=similarity(k,h['state'])
    if flat:w=np.ones_like(w)
    labels=h[reward]
    if shuffle:labels=labels[np.random.default_rng(SEED).permutation(len(labels))]
    # The pre-search score does not use retrieval status, current coverage, or body information.
    pred=support(w,labels.reshape(len(labels),-1)).reshape(n,len(keys),len(RATES))
    ix=eligible(defs)
    assert [defs[j]['arm']for j in ix]==keys
    values=np.zeros((n,m,len(RATES)))
    values[:,ix]=pred
    # Remaining arms were only generated in the later phase, and cannot win the search policy.
    signal=delivered(z,a,defs,rule)
    after=np.zeros_like(values)
    for i,j in enumerate(ix):
        kernel=similarity(signal[:,:,j].mean(0),h['signal'][:,i],SIGNAL)
        local=w*kernel*h['allowed'][None,:,i]
        after[:,j]=support(local,labels[:,i])
    return dict(z=z,a=a,defs=defs,signal=signal,pre=values,post=after)


def agenda(flow,mode,force=False):
    defs=flow['defs']
    columns=indices(defs,mode)
    values=flow['pre'][:,columns,1:].max(-1)
    best=np.argmax(values,axis=1)
    good=values.max(-1)>0.
    return columns[best],np.ones_like(good)if force else good


def override(flow,col,mode):
    """Controlled intervention on wording only. Preserve the intent and its binary decision."""
    defs=flow['defs']
    names=family(defs)
    adjusted=[]
    for j in col:
        goal=defs[j]['goal']
        adjusted.append(names.index(mode+'_'+str(goal))if goal>=0 else j)
    return np.asarray(adjusted)


def result(flow,col,ask,after='post',variant='new'):
    z=flow['z'];a=flow['a'];idx=np.arange(len(col));p=z['p']
    status=a['status'][idx,col]
    attempted=ask&(status!='stop')
    issued=attempted&np.isin(status,['search','empty'])
    heard=issued&(a['doc'][idx,col]!='')
    applicable=heard&a['allowed'][idx,col]
    if after in ('pre','post'):
        value=flow[after][idx,col]
        rate=np.array(RATES)[np.argmax(value,-1)]
    elif after=='always':rate=np.ones(len(idx))
    elif after=='hold':rate=np.zeros(len(idx))
    else:raise KeyError(after)
    signal=flow['signal'][:,idx,col]
    if variant!='new':
        # On an actual policy trajectory the previous evidence must have been requested.
        prev=priors(z)
        ok=(prev>=0)&applicable&applicable[prev]
        if variant=='previous':signal=signal[:,prev]
        elif variant=='reverse':signal=-signal;ok=applicable
        elif variant!='paired':raise ValueError(variant)
        signal=np.where(ok[None,:,None],signal,0.)
    step=np.where(applicable[None]&(np.ptp(signal,-1)>EPS),rate[None],0.)
    q=condition(p,signal,step)
    aligned=lambda x:np.broadcast_to(x,p.shape[:2]).copy()
    response=dict(p=q,pred=posterior(z,q),asked=aligned(attempted),request=aligned(np.where(issued,col,-1)),
                 observed=aligned(heard),step=step)
    strict(z,response)
    return response


def experiments(t,stage):
    main=predict(t,stage)
    z=main['z']
    out={'routine':absent(z)}
    for policy in ('auto','phrase','static','open',*IDS,*EXTRA):
        col,ask=agenda(main,policy)
        out[policy]=result(main,col,ask)
        out[policy+'_all']=result(main,col,ask|True)
        out[policy+'_force']=result(main,col,ask,'always')
    for mode in ('level','residual','paid','increment','static_state','shuffled'):
        altered=predict(t,stage,rule=mode if mode in KINDS else CORE,reward=mode if mode in TYPES else 'direct',
                         flat=mode=='static_state',shuffle=mode=='shuffled')
        for policy in ('auto','phrase','attach','open'):
            out[mode+'_'+policy]=result(altered,*agenda(altered,policy))
    for policy in ('attach','open'):
        col,ask=agenda(main,policy)
        out[policy+'_hidden']=result(main,col,ask,'hold')
        for control in ('previous','paired','reverse'):
            out[policy+'_'+control]=result(main,col,ask,variant=control)
        for foil in (*IDS,):
            handoff=override(main,col,foil)
            out[policy+'_to_'+foil]=result(main,handoff,ask)
        for foil in ('auto','static','phrase','initial','target','public','history'):
            alt,_=agenda(main,foil)
            out[policy+'_clock_'+foil]=result(main,alt,ask)
        out[policy+'_no_stop']=result(main,col,ask|True,'always')
    return out


def signature(stage):
    return dict(source=[sha(report(x))for x in (*phases(stage),stage)],stage=stage,seeds=list(SEEDS),
          program=sha(Path(__file__)),parents=[sha(Path(m.__file__))for m in (value_appear,value_consequence)],
          rates=list(RATES),rule=CORE,signal=SIGNAL,labels=sha(SETUP))


def run(stage):
    freeze(SPEC,stage,signature(stage),experiments,restrict=False)
    if stage=='cal':review_calibration(SPEC)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    run(p.parse_args().stage)
