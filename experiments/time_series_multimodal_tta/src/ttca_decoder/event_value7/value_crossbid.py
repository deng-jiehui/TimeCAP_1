"""Retain all assigned decisions, including vetoes, missing returns and paid abstentions."""
from value_counterbrief import (SEED,SEEDS,DAY,AREA,MIN,TASKS,STAGES,Path,OUT,read,utc,publish,save_npz,
       table,sha,digest,np,lru_cache,ArgumentParser,monotonic,history,limit,controls,state,training,
       posterior,sheets,data,WORDS,frequency,CONTRACT,defaultdict,Counter,SPEC,vote,stats,MOMENTS,
       EPS,eligible,current,reach,previous,role,moved,brier,ROOT,BOOK,ASK,MEASURE,VARIANTS,TYPES,
       cases,token,decode,evaluate,lessons_,syntax,heading,responses,aliases,similarity,DEST,ROUTES,AUTO,
       manual,labels,MODES,SUBSETS,delivery,strict,absent,freeze,review_calibration,pick,result,snapshot,
       BOUND,periods,file,credit,price,matrix,mapping,offer,read_at,load,mark as updated,ratings,
       rated,GUIDE,PLAIN,VERSIONS)
from value_proceeds import parent
import value_hearing,value_proceeds,value_counterbrief,value_revelation,value_backcast

TRIAL='crossbid'
LEAD=VERSIONS[0]
STAT='statistical'
PLANS=(*VERSIONS,*ROUTES,STAT)
READERS=('surprise','joint','joint_issues','daily','hourly','extremes','automatic','pattern','reported')
SCENES=('planned','keep','pay','force','all','mask','mean','prior')
RULES=('proper','paired','evidence','repeat','win')


def assessment(t,s,d,method=GUIDE,rule='proper'):
    quote=matrix(t,s)
    m=d['observed'].shape[1]
    seen=[quote.get(('issue'+str(j),method))for j in range(m)]
    costs=np.array([price(v,rule)if v else 0. for v in seen])
    accepted=np.array([[False,False]if not v else [v['contest_g']>EPS,v['defend_g']>EPS]for v in seen])
    return costs,accepted


def order(t,s,z,route,costs,f='title',bid=False):
    n=len(z['ids']);m=len(costs)
    if route==STAT:
        return np.full(n,int(np.argmax(costs)))
    sims=rated(t,z,s,route,f)
    assert sims.shape==(n,m)
    rank=sims.copy()
    if bid:
        # Metadata known before the request. Never use fresh document existence or content as a price.
        rank=np.where(costs[None]>0.,(1.+sims)*costs,-np.inf)
    return np.where(np.isfinite(rank).any(-1),np.argmax(rank,axis=1),-1)


def current_read(z,d,actions,style,scene):
    observed=read_at(d['observed'],actions).astype(bool)
    j=MODES.index(style)
    delta=read_at(d['score'][j],actions)
    assert not np.any(delta[~observed])
    if scene in ('mask','mean'):delta=np.zeros_like(delta)
    if scene=='prior':
        old=np.zeros_like(delta);memory={}
        for i,u in enumerate(actions):
            if u<0 or not observed[i]:continue
            if u in memory:
                e=memory[u]
                if z['times'][e]<z['times'][i]:old[i]=delta[e]
            memory[u]=i
        delta=old
    return observed,delta


def plan(t,s,route=LEAD,style=GUIDE,rule='proper',scene='planned',force=None,
         payment=None,field='title',bid=False,policy=None):
    z,d=load(t,s)
    assert scene in SCENES
    if t not in eligible():return absent(z)
    costs,allowed=assessment(t,s,d,style,rule)
    jj=order(t,s,z,route,costs,field,bid)if force is None else force
    proposed=jj>=0
    fee=costs[jj.clip(min=0)]>0.
    feasible=reach(z)if scene!='all'else np.ones_like(fee)
    issued=(feasible&(fee|(scene in ('pay','force','all'))))if payment is None else payment
    if policy is not None:
        proposed=policy['asked'][0];issued=policy['request'][0]>=0
        jj=policy['request'][0]
    request=np.where(issued&proposed,jj,-1)
    observed,delta=current_read(z,d,request,style,scene)
    side=role(z,delta)
    if scene not in ('force','keep','all'):
        gate=allowed[request.clip(min=0),(side>0).astype(int)]&(side!=0)
        delta=np.where(gate[:,None],delta,0.)
    return delivery(z,request,proposed,observed,delta)


def suite(t,s):
    z,d=load(t,s)
    def run(*x,**kw):return plan(t,s,*x,**kw)
    agent=run();paid=agent['request'][0]>=0
    out={'routine':absent(z),'agent':agent}
    for method in PLANS:
        if method==LEAD:continue
        out[method]=run(method)
        out[method+'_matched']=run(method,payment=paid)
    for rule in RULES[1:]:
        out[rule]=run(rule=rule);out[STAT+'_'+rule]=run(STAT,rule=rule)
    for style in READERS[1:]:
        out[style]=run(LEAD,style)
        out[style+'_matched']=run(LEAD,style,policy=agent)
        out[STAT+'_'+style]=run(STAT,style)
    for scene in SCENES[1:]:
        if scene=='mean':continue
        out[scene]=run(scene=scene)
    for style in ['expected','reported']:
        out['content_'+style]=run(style=style,policy=agent,scene='keep')
    out['details']=run(field='details')
    out['bid']=run(bid=True)
    out['target_bid']=run('target',bid=True)
    out['history_bid']=run('history',bid=True)
    # Distinct early proposals and reversed-sign controls, with exactly the original issued set.
    for method in ('sign','exception','unrestricted','reversed'):
        out[method]=run(style=method,policy=agent)
    return out


def spec(s):
    return dict(code=sha(Path(__file__)),scores=sha(file(s)),released=sha(parent(s)),proposals=sha(updated(s)),
        seed=SEED,seeds=list(SEEDS),methods=list(PLANS),reader=GUIDE,scenes=list(SCENES),
        selectors=list(RULES),backbone=sorted(eligible()),stage=s,read=1,
        helpers=[sha(Path(m.__file__))for m in (value_hearing,value_proceeds,value_counterbrief,
                  value_backcast,value_revelation)])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=SUBSETS);s=p.parse_args().stage
    freeze(TRIAL,s,spec(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
