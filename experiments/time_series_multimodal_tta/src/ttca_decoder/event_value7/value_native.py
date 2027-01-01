"""Credit the effect of a question on predictive jumps across the actual class boundaries."""
from value_surprise import (STAGES,TASKS,Path,sha,digest,read,OUT,np,SEED,SEEDS,Counter,defaultdict,
          lru_cache,ArgumentParser,joint,unique,stamp,bank,DF,EPS,stdtr,stdtrit,DAY)
from value_repeatable import (lead,periods,FRACTION,similarity,phases,posterior,absent,strict,priors,
          limit,freeze,review_calibration,names,publication,same_cost,accumulate,POST)
from value_credit import pay,features,FIXED,GENERATED
from value_news import AUTO,AGENT,OPEN,STYLES,TRAINED,FROZEN
from value_data import training,SETUP
from value_trials import result,pick,mark
import value_surprise,value_repeatable,value_credit

TRIAL='native'
DEPLOY=('cal','review')
RATES=np.array([0.,.5,1.,2.])
ALL_AUTO=(*FIXED,*AUTO)
ALL_AGENT=(*GENERATED,*AGENT)
POOLS=dict(agent=ALL_AGENT,auto=ALL_AUTO,joint=ALL_AUTO+ALL_AGENT,
        editor=AGENT,catalog=GENERATED,prepared=FIXED,script=AUTO,explore=OPEN,
        focus=TRAINED,words=FROZEN,naive=('history','public','target'),fresh=('initial','different'))
CHECKS=('agent','auto','joint','editor','explore')
CASES=(*POOLS,*OPEN,*STYLES,*FIXED,*GENERATED,'initial','target','public','history','different')
VARIANTS=('single','gross','header','table','writing','location','spread','combined','coarse',
        'proper','literal','hard','flat','shuffle','strict','recent')
DEFAULT='both'
CONTROL='header'


def delta_at(group,style):
    if style in ('location','spread'):
        return group['both']*np.array([style=='location',style=='spread'])
    if style=='combined':return group['both']+group['header']
    return group[style]


def move(p,signal,rate):
    """Location and log-scale shift for an ordered event. Keep all cutpoints in the same order."""
    assert len(p)==len(signal) and p.shape[1]==signal.shape[1]
    z=stdtrit(DF,np.cumsum(p[...,:-1],-1).clip(EPS,1.-EPS))
    extra=(1,)*(signal.ndim-p.ndim)
    u=z.reshape(*p.shape[:2],*extra,z.shape[-1])
    offset=rate*signal[...,0]
    uncertainty=rate*signal[...,1]
    level=(u-np.tanh(offset)[...,None])*np.exp(-np.tanh(uncertainty))[...,None]
    cdf=stdtr(DF,level)
    result=np.diff(cdf,axis=-1,prepend=0.,append=1.)
    keep=(offset==0.)&(uncertainty==0.)
    q=np.where(keep[...,None],p.reshape(*p.shape[:2],*extra,p.shape[-1]),result)
    assert np.isfinite(q).all()and q.min()>=-EPS
    return np.maximum(q,0.)


@lru_cache(14)
def delivered(t,stage):
    z,a,defs=joint(t,stage)
    index=unique(t,stage);v=bank(t,stage)
    pos=index['access']
    assert not np.any((a['doc']=='')!=(pos<0))
    return z,a,defs,index,v,pos


def unpack(t,stage,style):
    z,a,defs,index,v,pos=delivered(t,stage)
    ok=(pos>=0)&v['eligible'][pos]
    if style=='table':ok&=v['numeric'][pos]
    if style=='recent':ok&=~v['repeated'][pos]
    d=delta_at(v,DEFAULT if style=='recent' else style)
    return z,a,defs,np.where(ok[None,:,:,None],d[:,pos],0.),ok


def history(t,stage,style,rule,shuffle):
    first=limit(t,stage)
    rows=defaultdict(list)
    ids=None
    for s in phases(stage):
        z,a,defs,X,ok=unpack(t,s,style)
        use=z['end']<first
        u={k:(v[:,use]if k in ('p','off','slope','pred')else v[use])for k,v in z.items()}
        labels=training(t)[u['ix']]
        if shuffle:labels=np.random.default_rng(SEED).permutation(labels)
        signal=X[:,use]
        options=move(u['p'],signal[:,:,:,None,:],RATES)
        reward=pay(u,labels,options,rule)
        assert (reward[...,0]==0.).all()and (reward[~ok[use]]==0.).all()
        capture=dict(time=u['times'],end=u['end'],ids=u['ids'],lead=lead(u),valid=ok[use],
            x=features(u),reward=reward,change=signal.mean(0))
        if ids is not None:assert ids==names(defs)
        ids=names(defs)
        for k,v in capture.items():rows[k].append(v)
    hist={k:np.concatenate(v)for k,v in rows.items()}
    assert hist['end'].max()<first and len(set(hist['ids']))==len(hist['ids'])
    return dict(hist,names=ids)


def risk(w,reward,segments):
    prior=np.minimum.reduce([accumulate(w*m,reward)for m in segments])
    return prior.max(-1),RATES[prior.argmax(-1)]


def prepare(t,stage,variant='reference',reuse=None):
    style=variant if variant in ('header','table','writing','spread','location','combined','coarse','recent')else DEFAULT
    rule=variant if variant in ('proper','literal','hard')else 'joint'
    z,a,defs,signal,ok=unpack(t,stage,style)
    key=(style,rule,variant=='shuffle')
    if reuse is None:reuse={}
    if key not in reuse:reuse[key]=history(t,stage,*key)
    h=reuse[key]
    assert names(defs)==h['names'] and not set(z['ids'])&set(h['ids'])
    w=similarity(lead(z),h['lead'])
    if variant!='flat':w*=similarity(features(z),h['x'])
    axes=periods(h['time'],h['end'],variant!='single')
    value,level=risk(w,h['reward'],axes)
    visible=np.asarray([d['status']in ('search','dynamic')for d in defs])
    if variant=='strict':
        visible&=np.array([d['score']>.5 or d['goal']<0 for d in defs])
    if variant!='gross':
        value*=np.array([(.25+.75*d['score'])**.5 if d['goal']>=0 else 1. for d in defs])
    value[:,~visible]=-np.inf
    return dict(z=z,defs=defs,a=a,ok=ok,signal=signal,h=h,w=w,score=value,rate=level,axes=axes,
        style=style,rule=rule,t=t,stage=stage)


def pool(ctx,key):
    options=POOLS.get(key,(key,))
    return np.array([j for j,d in enumerate(ctx['defs'])if d['mode']in options],int)


def ask(ctx,key):
    columns=pool(ctx,key)
    assert len(columns)
    scores=ctx['score'][:,columns]
    j=scores.argmax(1)
    return columns[j],scores.max(1)>0.


def translate(ctx,col,which):
    rows=ctx['defs'];keys=names(rows)
    mapping=[]
    for j in col:
        d=rows[j]
        if d['goal']<0:key='target'if which<3 else 'initial'
        else:
            if d['mode']in FIXED+GENERATED:
                pattern=FIXED+GENERATED
            else:pattern=FROZEN+TRAINED
            key=pattern[which]+'_'+str(d['goal'])
        mapping.append(keys.index(key))
    return np.array(mapping,int)


def post(ctx,col,valid):
    h=ctx['h']
    signal=ctx['signal'][:,np.arange(len(col)),col].mean(0)
    rate=np.zeros(len(col))
    for j in np.unique(col[valid]):
        I=np.flatnonzero(valid&(col==j))
        w=ctx['w'][I]*similarity(signal[I],h['change'][:,j],POST)*h['valid'][None,:,j]
        rate[I]=risk(w,h['reward'][:,j],ctx['axes'])[1]
    return rate


def plan(ctx,col,ask_,method='normal'):
    z=ctx['z'];i=np.arange(len(col))
    tried,paid,seen,usable=publication(ctx,col,ask_)
    if method=='before':r=ctx['rate'][i,col]*usable
    elif method=='forced':r=usable.astype(float)
    elif method=='never':r=np.zeros(len(col))
    else:r=post(ctx,col,usable)
    d=ctx['signal'][:,i,col]
    if method=='masked':
        _,_,_,index,v,access=delivered(ctx['t'],ctx['stage'])
        d=v['header'][:,access[i,col]]
    if method in ('paired','past'):
        prev=priors(z)
        r*=usable[prev]&(prev>=0)
        if method=='past':d=d[:,prev]
    p=move(z['p'],d,r)
    align=lambda v:np.broadcast_to(v,z['pred'].shape).copy()
    entry=dict(p=p,pred=posterior(z,p),asked=align(tried),observed=align(seen),
            request=align(np.where(paid,col,-1)),step=align(r)*np.any(p!=z['p'],axis=-1))
    strict(z,entry)
    return entry


def suite(t,stage):
    cache={}
    main=prepare(t,stage,reuse=cache)
    out={'routine':absent(main['z'])}
    for key in CASES:
        col,query=ask(main,key)
        out[key]=plan(main,col,query)
        if key not in CHECKS:continue
        out[key+'_always']=plan(main,col,query|True)
        for method in ('before','forced','never','masked','paired','past'):
            out[key+'_'+method]=plan(main,col,query,method)
        for control in ('auto','target','public','history','naive'):
            j=ask(main,control)[0]
            paid=same_cost(main,col,query,j)
            out[key+'_clock_'+control]=plan(main,j,paid)
        for j,mode in enumerate(('title','template','terms','base','advice','revise')):
            other=translate(main,col,j)
            paid=publication(main,col,query)[1]
            if j<3:paid=same_cost(main,col,query,other)
            out[key+'_words_'+mode]=plan(main,other,paid)
    for variant in VARIANTS:
        ctx=prepare(t,stage,variant,cache)
        for key in CHECKS:
            out[variant+'_'+key]=plan(ctx,*ask(ctx,key))
            if variant=='header':out['header_same_'+key]=plan(ctx,*ask(main,key))
    return out


def settings(stage):
    return dict(seed=SEED,seeds=list(SEEDS),program=sha(Path(__file__)),data=sha(SETUP),
        parents=[sha(Path(m.__file__))for m in (value_credit,value_repeatable,value_surprise)],
        inputs=[sha(stamp(s))for s in (*phases(stage),stage)],rates=RATES.tolist(),split=FRACTION)


def run(stage):
    freeze(TRIAL,stage,settings(stage),suite,restrict=False)
    if stage=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    run(p.parse_args().stage)
