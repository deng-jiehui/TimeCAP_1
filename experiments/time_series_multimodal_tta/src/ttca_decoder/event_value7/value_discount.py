"""Assign credit for visible evidence separately from the credit for recalibrating the prior."""
from value_exchange import (receipts,report,issues,STUDY,TASKS,BASE,SEED,SEEDS,SETUP,Path,read,publish,sha,
       digest,table,MODES,ArgumentParser,OUT,np,monotonic,utc,defaultdict,Counter,lru_cache,strict,absent,
       posterior,brier,metrics,limit,features,similarity,training,phases,priors,mix)
from value_gambit import EXTRA,FIXED,GENERATED
from value_trials import freeze,review_calibration
import value_exchange,value_gambit

HOME=STUDY/'contracts'
TRIAL='discount'
METHOD='context'
SECTIONS=('fit','cal')
STAGES=('cal','review')
LEVELS=(0.,.125,.25,.5)
GOALS=('utility','extra','absolute')
POST=4.
RESERVE=8.
EPS=1.e-10


def names(defs):return [d['arm']for d in defs]


def slope(z,y,q,ok):
    """The proper-score improvement is exactly linear minus quadratic in trust.
    Compute it per base seed before averaging. Missing and blocked observations have zero credit."""
    p=z['p'][:,:,None,:]
    difference=np.where(ok[...,None],q-p,0.)
    gap=np.eye(p.shape[-1])[y][:,None]-p
    linear=(gap*difference).sum(-1).mean(0)
    square=.5*(difference**2).sum(-1).mean(0)
    return np.stack((linear,square),-1)


def maximum(x,rates=LEVELS):
    options=np.asarray(rates)
    gain=options*(x[...,0,None]-options*x[...,1,None])
    at=np.argmax(gain,axis=-1)
    return options[at],np.take_along_axis(gain,at[...,None],-1)[...,0]


def accumulate(weights,values):
    total=weights.sum(1,keepdims=True)
    avg=weights@values.reshape(len(values),-1)/(RESERVE+total)
    return avg.reshape((len(weights),*values.shape[1:]))


def field(a,b,method,version='full'):
    valid=b['eligible']
    if version=='matched':valid=valid&(a['on']|a['allowed'])
    if version=='veto':valid=valid&a['allowed']
    return b[method],valid


@lru_cache(36)
def lessons(t,s,method,version='full',changed=False):
    assert s in SECTIONS
    z,a,defs,b=receipts(t,s)
    p=features(z)
    y=training(t)[z['ix']]
    if changed:y=np.random.default_rng(SEED).permutation(y)
    q,ok=field(a,b,method,version)
    return dict(names=names(defs),time=z['times'],settle=z['end'],ids=z['ids'],x=p,valid=ok,
         direct=slope(z,y,q,ok),blind=slope(z,y,b['blind'],ok),signals=q-z['p'].mean(0)[:,None])


def prior(t,stage,defs,method,version,changed):
    out=defaultdict(list)
    first=limit(t,stage)
    ids=names(defs)
    for s in phases(stage):
        prev=lessons(t,s,method,version,changed)
        known=prev['names']
        ix=np.flatnonzero(prev['settle']<first)
        for k in ('ids','time','settle','x'):out[k].append(prev[k][ix])
        for k in ('valid','direct','blind','signals'):
            hist=prev[k][ix]
            frame=np.zeros((len(ix),len(ids),*hist.shape[2:]),dtype=hist.dtype)
            for j,name in enumerate(ids):
                if name in known:frame[:,j]=hist[:,known.index(name)]
            out[k].append(frame)
    values={k:np.concatenate(v)for k,v in out.items()}
    assert values['settle'].max()<first and len(set(values['ids']))==len(values['ids'])
    return values


def trade(x,shadow,goal):
    level,direct=maximum(x)
    _,bias=maximum(shadow)
    if goal=='absolute':worth=direct
    elif goal=='utility':worth=direct-.5*bias
    elif goal=='extra':worth=direct-bias
    else:raise ValueError(goal)
    return np.where(worth>0.,level,0.),worth


def search_value(z,h,goal,flat):
    x=features(z)
    w=np.ones((len(x),len(h['x']))) if flat else similarity(x,h['x'])
    value=accumulate(w,h['direct'])
    shadow=accumulate(w,h['blind'])
    level,worth=trade(value,shadow,goal)
    return dict(rate=level,value=worth,weights=w,raw=value,null=shadow)


def offer(t,stage,method=METHOD,goal='utility',version='full',flat=False,changed=False):
    z,a,defs,v=receipts(t,stage)
    h=prior(t,stage,defs,method,version,changed)
    assert h['settle'].max()<z['times'].min()
    assert not (set(h['ids'])&set(z['ids']))
    pre=search_value(z,h,goal,flat)
    # Initial semantic judgment is a soft prior. Empirical feedback can outweigh it.
    cred=np.array([(.25+.75*d['score'])**.5 if d['goal']>=0 else 1. for d in defs])
    seen=np.asarray([d['status']in ('dynamic','search') for d in defs])
    score=pre['value']*cred[None]
    score[:,~seen]=-np.inf
    q,ok=field(a,v,method,version)
    return dict(z=z,a=a,defs=defs,current=q,ok=ok,v=v,pre=pre,history=h,score=score,goal=goal)


def proposal(defs,policy):
    if policy=='expert':subset=(*GENERATED,'initial','different')
    elif policy=='robot':subset=(*FIXED,'history','public','target')
    elif policy=='naive':subset=('history','public','target')
    elif policy=='free':subset=('initial','different')
    elif policy=='joint':subset=(*FIXED,*GENERATED,*EXTRA)
    elif policy=='spelling':subset=GENERATED
    elif policy=='named':subset=FIXED
    else:subset=(policy,)
    pool=np.asarray([i for i,d in enumerate(defs) if d['mode']in subset],int)
    assert len(pool)
    return pool


def select(ctx,policy):
    pool=proposal(ctx['defs'],policy)
    scores=ctx['score'][:,pool]
    j=pool[scores.argmax(-1)]
    enabled=scores.max(-1)>0.
    return j,enabled


def reword(ctx,col,mode):
    defs=ctx['defs']
    keys=names(defs)
    changes=[]
    for i in col:
        x=defs[i]
        if x['goal']<0:
            target='target' if mode in FIXED else 'initial'
        else:target=mode+'_'+str(x['goal'])
        changes.append(keys.index(target))
    return np.asarray(changes)


def settle(ctx,col):
    z,h=ctx['z'],ctx['history']
    idx=np.arange(len(col))
    current=ctx['current'][idx,col]-z['p'].mean(0)
    w=ctx['pre']['weights']
    levels=np.zeros(len(col))
    for j in np.unique(col):
        rows=np.flatnonzero(col==j)
        weight=w[rows]*similarity(current[rows],h['signals'][:,j],POST)*h['valid'][None,:,j]
        reward=accumulate(weight,h['direct'][:,j])
        shadow=accumulate(weight,h['blind'][:,j])
        levels[rows]=trade(reward,shadow,ctx['goal'])[0]
    return levels


def publication(ctx,col,ask):
    idx=np.arange(len(col))
    status=ctx['a']['status'][idx,col]
    attempted=ask&(status!='stop')
    issued=attempted&np.isin(status,['search','empty'])
    heard=issued&(ctx['a']['doc'][idx,col]!='')
    observable=heard&ctx['ok'][idx,col]
    return attempted,issued,heard,observable


def assign(z,q,col,rate,traces):
    attempted,issued,heard,measured=traces
    step=np.where(measured,rate,0.)
    active=step>0.
    if active.any():np.testing.assert_allclose(q[active].sum(-1),1.,atol=EPS)
    p=mix(z['p'],q,step)
    align=lambda values:np.broadcast_to(values,z['pred'].shape).copy()
    trial=dict(p=p,pred=posterior(z,p),asked=align(attempted),request=align(np.where(issued,col,-1)),
               observed=align(heard),step=align(step))
    strict(z,trial)
    return trial


def action(ctx,col,ask,control='full',reading='conditional'):
    """Suppressed-content replacements on the same support use the observed gate, explicitly for diagnosis."""
    z=ctx['z'];v=ctx['v'];idx=np.arange(len(col))
    traces=publication(ctx,col,ask)
    if reading=='conditional':rate=settle(ctx,col)
    elif reading=='before':rate=ctx['pre']['rate'][idx,col]
    elif reading=='forced':rate=np.full(len(idx),.25)
    elif reading=='never':rate=np.zeros(len(idx))
    else:raise KeyError(reading)
    q=ctx['current'][idx,col]
    paired=traces[-1]
    if control=='full':pass
    elif control in ('blind','mean'):
        q=v[control][idx,col]
    elif control in ('same','previous'):
        prev=priors(z)
        use=(prev>=0)&paired&paired[prev]
        rate=rate*use
        if control=='previous':q=q[prev]
    elif control in ('earlier','matched'):
        rate=rate*v['vintage'][idx,col]
        if control=='earlier':q=v['earlier'][idx,col]
    else:raise ValueError(control)
    return assign(z,q,col,rate,traces)


def experiment(t,stage):
    ctx=offer(t,stage)
    z=ctx['z']
    out={'routine':absent(z)}
    for policy in ('expert','robot','joint','naive','free','named','spelling',*FIXED,*GENERATED,*EXTRA):
        col,ask=select(ctx,policy)
        out[policy]=action(ctx,col,ask)
        out[policy+'_all']=action(ctx,col,ask|True)
        out[policy+'_pre']=action(ctx,col,ask,reading='before')
        out[policy+'_forced']=action(ctx,col,ask,reading='forced')
    for key in ('alone','blend','analog','blind','absolute','extra','flat','veto','matched','shuffle'):
        variant=offer(t,stage,method=key if key in MODES else METHOD,goal=key if key in GOALS else 'utility',
               version=key if key in ('veto','matched')else 'full',flat=key=='flat',changed=key=='shuffle')
        for policy in ('expert','robot','joint'):
            out[key+'_'+policy]=action(variant,*select(variant,policy))
    for policy in ('expert','joint'):
        col,ask=select(ctx,policy)
        for control in ('blind','mean','previous','same','earlier','matched'):
            out[policy+'_'+control]=action(ctx,col,ask,control)
        for method in (*FIXED,*GENERATED):
            out[policy+'_words_'+method]=action(ctx,reword(ctx,col,method),ask)
        for other in ('robot','expert','naive','free','target','public','history'):
            out[policy+'_clock_'+other]=action(ctx,select(ctx,other)[0],ask)
        out[policy+'_hold']=action(ctx,col,ask,reading='never')
    return out


def recipe(stage):
    return dict(documents=[sha(issues(s))for s in (*phases(stage),stage)],
            forecasts=[sha(report(s))for s in (*phases(stage),stage)],program=sha(Path(__file__)),
            code=[sha(Path(m.__file__))for m in (value_exchange,value_gambit)],
            seeds=list(SEEDS),rates=list(LEVELS),post=POST,seed=SEED,trial=stage,reader=METHOD)


def run(stage):
    freeze(TRIAL,stage,recipe(stage),experiment,restrict=False)
    if stage=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    run(p.parse_args().stage)
