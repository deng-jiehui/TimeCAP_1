"""Use historical changes in the downstream decision to learn which questions to ask and when to keep."""
from value_discount import (np,defaultdict,Counter,EPS,OUT,Path,sha,TASKS,SEED,SEEDS,freeze,report,
        review_calibration,receipts,SETUP,offer,issues,STAGES,RESERVE,POST,LEVELS,phases,limit,posterior,
        strict,absent,publication,assign,select,reword,proposal,training,similarity,features,priors,
        lru_cache,ArgumentParser,names,accumulate,FIXED,GENERATED,EXTRA,recipe,read)
from value_bridge import revise
from scipy.special import softmax
import value_discount,value_bridge

TRIAL='credit'
DEFAULT='joint'
TEMPERATURE=.125
H=64.
TARGETS=('joint','proper','decision','hard','literal')
MODES=('context','blend','blind','analog','alone')
STEPS=np.asarray(LEVELS)


def pay(z,y,options,rule=DEFAULT):
    """Score a vector of offers, including refusals. No label alignment by position across tasks."""
    # options: seed x origin x action x rate x class.
    k=options.shape[-1]
    assert options.shape[:2]==z['pred'].shape and options.ndim==5 and len(y)==options.shape[1]
    p=z['p'][:,:,None,None,:]
    truth=np.eye(k)[y][:,None,None,:]
    proper=.5*((truth-p)**2-(truth-options)**2).sum(-1)
    if rule=='proper':return proper.mean(0)
    off=z['off'][:,:,None,None,:]*H
    slope=z['slope'][:,:,None,None,:]*H
    def action(v):
        u=off+slope*v
        return np.eye(k)[u.argmax(-1)] if rule in ('hard','literal') else softmax(u/TEMPERATURE,axis=-1)
    # Credit both gain and harm for the decision that would have been issued.
    realized=truth if rule=='literal' else off+slope*truth
    step=(realized*(action(options)-action(p))).sum(-1)
    if rule in ('joint','hard'):step+=proper
    elif rule not in ('decision','literal'):raise KeyError(rule)
    return step.mean(0)


def proposals(z,q,b,valid,method):
    p=z['p'][:,:,None,None,:]
    rate=valid[...,None]*STEPS
    p=np.broadcast_to(p,(len(p),*rate.shape,p.shape[-1]))
    return revise(p,q[:,:,None,:],b[:,:,None,:],rate,method)


def targets(z,y,q,b,valid,rule,method):
    out=pay(z,y,proposals(z,q,b,valid,method),rule)
    assert (out[...,0]==0.).all() and (out[~valid]==0.).all()
    return out


def learned(t,stage,defs,mode,rule,method,shuffled=False,loader=receipts):
    first=limit(t,stage)
    labels=names(defs)
    out=defaultdict(list)
    for part in phases(stage):
        assert part in ('fit','cal')
        old,source,k,v=loader(t,part)
        cols=names(k)
        ok=old['end']<first
        y=training(t)[old['ix'][ok]]
        if shuffled:y=np.random.default_rng(SEED).permutation(y)
        u={f:(w[:,ok]if f in ('p','off','slope','pred')else w[ok])for f,w in old.items()}
        # Ignore columns unavailable in early training, e.g. a later writer.
        here=np.asarray([j for j,key in enumerate(labels)if key in cols],int)
        other=np.asarray([cols.index(labels[j])for j in here],int)
        n=len(y);m=len(defs)
        def select_(raw):
            a=np.zeros((n,m,*raw.shape[2:]),dtype=raw.dtype)
            a[:,here]=raw[ok][:,other]
            return a
        q=select_(v[mode]);b=select_(v['blind']);valid=select_(v['eligible'])
        reward=targets(u,y,q,b,valid,rule,method)
        null=targets(u,y,b,b,valid,rule,method)
        x=features(u)
        observed=q-u['p'].mean(0)[:,None]
        record=dict(reward=reward,null=null,x=x,observed=observed,valid=valid,end=u['end'],ids=u['ids'],
                 signal=q,blank=b,truth=y,actual=select_(source['actual']),passage=select_(source['passage']),
                 doc=select_(source['doc']),off=u['off'].transpose(1,0,2),slope=u['slope'].transpose(1,0,2),
                 pred=u['pred'].T,p=u['p'].transpose(1,0,2),times=u['times'])
        for key,val in record.items():out[key].append(val)
    h={f:np.concatenate(v)for f,v in out.items()}
    assert len(set(h['ids']))==len(h['ids']) and max(h['end'])<first
    return h


def optimize(gain,null,weight):
    # A separate keep action has value zero even if every positive action is harmful.
    assert (gain[...,0]==0.).all() and (null[...,0]==0.).all()
    choice=gain.argmax(-1)
    level=STEPS[choice]
    value=gain.max(-1)-weight*null.max(-1)
    return np.where(value>0.,level,0.),value


def plan(z,defs,h,flat,discount):
    geometry=features(z)
    w=np.ones((len(geometry),len(h['x']))) if flat else similarity(geometry,h['x'])
    gain=accumulate(w,h['reward']);shadow=accumulate(w,h['null'])
    rate,price=optimize(gain,shadow,discount)
    prior=np.array([(.25+.75*d['score'])**.5 if d['goal']>=0 else 1. for d in defs])
    valid=np.asarray([d['status']in ('dynamic','search') for d in defs])
    score=price*prior
    score[:,~valid]=-np.inf
    return dict(weights=w,rate=rate,score=score,gain=gain,null=shadow,x=geometry)


def context(t,stage,mode='context',rule=DEFAULT,method='raw',flat=False,shuffled=False,
            discount=.5,loader=receipts):
    z,a,defs,v=loader(t,stage)
    h=learned(t,stage,defs,mode,rule,method,shuffled,loader)
    assert h['end'].max()<z['times'].min() and not (set(h['ids'])&set(z['ids']))
    pre=plan(z,defs,h,flat,discount)
    return dict(z=z,a=a,defs=defs,v=v,current=v[mode],mode=mode,h=h,history=h,pre=pre,
        method=method,rule=rule,discount=discount,ok=v['eligible'],score=pre['score'])


def post(ctx,col,heard,way='same'):
    """Focus on the article that was paid for, never use other queries' current response."""
    h,z=ctx['h'],ctx['z']
    idx=np.arange(len(col))
    if way=='never':return np.zeros(len(idx))
    if way=='forced':return np.full(len(idx),.25)
    if way=='before':return ctx['pre']['rate'][idx,col]
    level=np.zeros(len(idx))
    w=ctx['pre']['weights']
    q=ctx['current'][idx,col]-z['p'].mean(0)
    if way=='same':
        pool=col
    elif way=='reported':
        pool=ctx['a']['actual'][idx,col]
    else:raise KeyError(way)
    for label in np.unique(pool[heard]):
        interest=np.flatnonzero(heard&(pool==label))
        if way=='same':
            origin=np.flatnonzero(h['valid'][:,label])
            j=np.full(len(origin),label)
        else:
            origin,j=np.nonzero((h['actual']==label)&h['valid'])
            # Avoid counting one article multiple times if many queries returned it.
            entries={}
            for a,b in zip(origin,j):
                entries[a,h['doc'][a,b],h['passage'][a,b]]=b
            origin=np.array([r[0]for r in entries],int)
            j=np.array(list(entries.values()),int)
        if not len(origin):continue
        count=np.bincount(origin)
        same=similarity(q[interest],h['observed'][origin,j],POST)
        weight=w[interest][:,origin]*same/count[origin]
        gain=accumulate(weight,h['reward'][origin,j])
        shadow=accumulate(weight,h['null'][origin,j])
        level[interest]=optimize(gain,shadow,ctx['discount'])[0]
    return level


def apply(ctx,col,ask,way='same',control='now'):
    z,v=ctx['z'],ctx['v']
    rows=np.arange(len(col))
    visible=publication(ctx,col,ask)
    _,issued,heard,ok=visible
    rate=post(ctx,col,ok,way)*ok
    q=ctx['current'][rows,col]
    b=v['blind'][rows,col]
    if control=='blank':q=b
    elif control in ('pair','lag'):
        old=priors(z)
        rate=rate*((old>=0)&ok[old])
        if control=='lag':q=q[old];b=b[old]
    elif control in ('recent','former'):
        assert ctx['mode']=='blend'
        rate=rate*v['vintage'][rows,col]
        if control=='former':q=v['earlier'][rows,col]
    elif control!='now':raise KeyError(control)
    p=revise(z['p'],q,b,rate,ctx['method'])
    align=lambda x:np.broadcast_to(x,z['pred'].shape).copy()
    step=np.where(np.any(p!=z['p'],axis=-1),rate,0.)
    record=dict(p=p,pred=posterior(z,p),asked=align(visible[0]),observed=align(heard),step=step,
                request=align(np.where(issued,col,-1)))
    strict(z,record)
    return record


def suite(t,stage):
    ctx=context(t,stage)
    out=dict(routine=absent(ctx['z']))
    for tag in ('expert','robot','joint','named','free','naive','spelling',*EXTRA,*FIXED,*GENERATED):
        col,ask=select(ctx,tag)
        out[tag]=apply(ctx,col,ask)
        out[tag+'_paid']=apply(ctx,col,ask|True)
        for way in ('reported','before','forced'):out[tag+'_'+way]=apply(ctx,col,ask,way)
    for tag in ('expert','robot'):
        col,ask=select(ctx,tag)
        for control in ('blank','pair','lag'):out[tag+'_'+control]=apply(ctx,col,ask,control=control)
        for which in ('robot','expert','naive','target','history','initial','public'):
            out[tag+'_clock_'+which]=apply(ctx,select(ctx,which)[0],ask)
        for form in (*FIXED,*GENERATED):
            out[tag+'_word_'+form]=apply(ctx,reword(ctx,col,form),ask)
    for kind in ('proper','decision','hard','literal','blend','blind','alone','analog',
                 'log','uniform','shuffle','flat','absolute','additional'):
        flow=context(t,stage,mode=kind if kind in MODES else 'context',
            rule=kind if kind in TARGETS else DEFAULT,method=kind if kind in ('log','uniform')else'raw',
            flat=kind=='flat',shuffled=kind=='shuffle',
            discount=0. if kind=='absolute'else 1. if kind=='additional'else .5)
        for tag in ('expert','robot','joint'):
            col,ask=select(flow,tag)
            out[kind+'_'+tag]=apply(flow,col,ask)
            if kind=='blend':
                for control in ('recent','former'):
                    out['blend_'+tag+'_'+control]=apply(flow,col,ask,control=control)
    return out


def run(stage):
    config=dict(inputs=recipe(stage),program=sha(Path(__file__)),temperature=TEMPERATURE,history=H,
              utility=DEFAULT,controls=[sha(Path(m.__file__))for m in (value_bridge,value_discount)])
    freeze(TRIAL,stage,config,suite,restrict=False)
    if stage=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    run(p.parse_args().stage)
