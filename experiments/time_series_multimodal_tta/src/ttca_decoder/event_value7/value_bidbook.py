"""One timed request. Hold, automatic retrieval and open authored queries have the same prior."""
from value_odds import (HOME,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,absent,strict,
       freeze,review_calibration,pick,result,snapshot,delivery,library,terms,STATION,ARTICLE,VIEW,MIN,KEYS,
       periods,current,FOLLOW,BILLS,prior,previous_indices,score,CONTRACT,frequency,re,groups,series,residual,
       feedback,select,match,VERSIONS,TOL,FOLDER,WRITERS,STAGES,DEPLOY,REFERENCE,AUTOMATIC,CLIP,CELLS,
       stamp as estimates,load,messages,open_,posterior_,fast,coupling)
import value_odds
from value_option import (COLUMNS,RULES,RANK,REDUCE,prior_value,marker as fees,quote,merit)
import value_option

TRIAL='quote'
PURCHASE=HOME/'actions'
ANCHOR='complete'
INDEXES=('gain','calendar','flat')
POST=('by_reply','none','by_side','positive','negative')


@lru_cache(56)
def baseline(t,s,anchor):
    return prior(t,s,anchor)


@lru_cache(84)
def value(t,s,v,anchor):
    z=baseline(t,s,anchor);d=load(t,s)
    mu,beta,a,b=messages(z,d,v)
    return prior_value(z,d['c'],mu,a,b),beta


def propose(t,s,writer,anchor,rule=RANK,view='gain',include=None,avoid=None):
    v,beta=value(t,s,writer,anchor)
    weights=merit(quote(t,s,writer),rule)*(beta>TOL)
    if include is not None or avoid is not None:
        group=np.array([r['kind']for r in load(t,s)['layout']])
        if include is not None:weights*=group==include
        if avoid is not None:weights*=group!=avoid
    if view=='gain':return v*weights
    if view=='flat':return (v>TOL)*weights
    if view=='calendar':return np.broadcast_to(weights,v.shape).copy()
    raise KeyError(view)


def order(scores):
    ids=np.where(scores.max(1)>TOL,scores.argmax(1),-1)
    return ids,ids>=0


def buy(t,s,writer,anchor,rule,view,keep,match_,include,avoid):
    if keep is not None:return keep['request'][0],keep['asked'][0]
    scores=propose(t,s,writer,anchor,rule,view,include,avoid)
    idx,ask=order(scores)
    if match_ is not None:
        # Paid on the very same dates. The automatic route may decline to use its purchased result.
        paid=match_['request'][0]>=0
        best=propose(t,s,writer,anchor,'exante','calendar',include,avoid)
        alternate=np.where(best.max(1)>TOL,best.argmax(1),match_['request'][0])
        idx=np.where(paid,np.where(ask,idx,alternate),-1)
        ask=paid
    return idx,ask


def permission(z,d,r,j,flag,post):
    pos=flag==1.
    if post=='none':return np.ones(len(j),bool)
    if post=='by_reply':return np.where(pos,r['event'][j],r['absent'][j])>TOL
    if post=='by_side':
        compatible=(current(z)[0]==d['c'][j])==pos
        return np.where(compatible,r['preserve'][j],r['reverse'][j])>TOL
    if post in ('positive','negative'):return (pos==(post=='positive'))
    raise KeyError(post)


def execute(z,d,writer,paid,ask,r,channel='seen',design='coherent',post=REDUCE,extra=True):
    i=np.arange(len(paid));j=paid.clip(min=0)
    s,found,flag=open_(z,d,writer,channel,design)
    read_=(paid>=0)&found[i,j]
    keep=permission(z,d,r,j,flag[i,j],post)&read_&extra
    shift=np.where(keep[None],s[:,i,j],0.)
    p=posterior_(z['p'],d['c'][j],shift)
    def rep(x):return np.broadcast_to(x,z['pred'].shape).copy()
    out=dict(p=p,pred=posterior(z,p),request=rep(paid),observed=rep(read_),asked=rep(ask),
             step=abs(p-z['p']).max(-1))
    strict(z,out)
    return out


def play(t,s,v=REFERENCE,anchor=ANCHOR,rule=RANK,view='gain',keep=None,match_=None,channel='seen',
        post=REDUCE,design='coherent',include=None,avoid=None):
    z=baseline(t,s,anchor)
    if t not in eligible():return absent(z)
    idx,ask=buy(t,s,v,anchor,rule,view,keep,match_,include,avoid)
    extra=True
    if match_ is not None:
        extra=propose(t,s,v,anchor,rule,view,include,avoid).max(1)>TOL
    return execute(z,load(t,s),v,idx,ask,quote(t,s,v),channel,design,post,extra)


def suite(t,s):
    def action(*args,**kw):return play(t,s,*args,**kw)
    agent=action();auto=action(AUTOMATIC)
    out=dict(routine=absent(baseline(t,s,'routine')),complete=absent(baseline(t,s,ANCHOR)),agent=agent)
    for v in WRITERS:
        if v==REFERENCE:continue
        out[v]=action(v)
    out['no_terms']=action(keep=agent,design='empty')
    out['previous']=action(keep=agent,channel='past')
    out['strict_clock']=action(keep=agent,channel='strict')
    out['excerpt']=action(keep=agent,channel='excerpt')
    out['naive']=action(keep=agent,design='naive')
    out['opposite']=action(keep=agent,design='reverse')
    for post in POST:
        out['post_'+post]=action(keep=agent,post=post)
    for v in (AUTOMATIC,'local','single','same_count','scrambled','blank'):
        out['same_'+v]=action(v,keep=agent)
        out['same_all_'+v]=action(v,keep=agent,post='none')
        out['equal_'+v]=action(v,match_=agent)
    out['agent_same_auto']=action(keep=auto)
    out['agent_equal_auto']=action(match_=auto)
    for a in ('routine',):
        out['agent_from_'+a]=action(anchor=a)
        out['auto_from_'+a]=action(AUTOMATIC,anchor=a)
    for method,v in [('agent',REFERENCE),('auto',AUTOMATIC)]:
        for key in RULES:
            if key!=RANK:out[method+'_'+key]=action(v,rule=key)
        for option in ('flat','calendar'):out[method+'_'+option]=action(v,view=option)
        for kind in (STATION,ARTICLE,VIEW):
            out[method+'_without_'+kind]=action(v,avoid=kind)
            out[method+'_only_'+kind]=action(v,include=kind)
        out[method+'_always']=action(v,rule='exante',view='calendar',post='none')
        out[method+'_first']=action(v,rule='exante',post='none')
    return out


def spec(s):
    return dict(code=sha(Path(__file__)),estimates=sha(estimates(s)),prices=sha(fees(s)),
        original=sha(snapshot(FOLLOW,s)),bills=sha(BILLS/s/'totals.json'),base=ANCHOR,
        winner=REFERENCE,automatic=AUTOMATIC,foregone=REDUCE,rule=RANK,seed=SEED,seeds=list(SEEDS),
        modules=[sha(Path(m.__file__))for m in (value_odds,value_option)])


def audit(s):
    source=snapshot(TRIAL,s);f=PURCHASE/s/'complete.json'
    if f.exists():assert read(f)['input']==sha(source);return
    rows=[]
    for t in TASKS:
        p=result(TRIAL,t,s);z=baseline(t,s,ANCHOR);d=load(t,s)
        for arm in p['arms']:
            a=pick(p,arm);reader=reader_for(arm)
            for i in np.flatnonzero(a['request'][0]>=0):
                j=int(a['request'][0,i]);candidate=d['layout'][j]
                ix=int(d['pre'if arm=='previous'else'ix'][i])
                r=library(t)[candidate['column']]
                w=d['choices'][j][reader];at=int(r['clock'][ix])
                if a['observed'][0,i]:assert 0<at<int(z['times'][i])and w
                row=dict(task=t,id=z['ids'][i],i=i,arm=arm,j=j,**candidate,reader=reader,
                   words='; '.join(r['tokens'][idx]for idx in w),issued=at,cut=z['times'][i],
                   evidence=r['links'][ix],observed=int(a['observed'][0,i]),accepted=int(a['step'][:,i].max()>0))
                rows.append(row)
    publish(f,dict(input=sha(source),table=table(f.with_suffix('.csv'),rows),utc=utc()))


def reader_for(arm):
    if arm in WRITERS:return arm
    if arm.startswith('auto_'):return AUTOMATIC
    for front in ('same_all_','same_','equal_'):
        if arm.startswith(front):return arm[len(front):]
    return REFERENCE


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);s=p.parse_args().stage
    freeze(TRIAL,s,spec(s),suite,False)
    audit(s)
    if s=='cal':review_calibration(TRIAL)
