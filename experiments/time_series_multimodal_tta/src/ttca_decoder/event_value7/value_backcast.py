"""Compare one-issue decisions, including refusing to pay and refusing to change an issued prediction."""
from value_appraise import (SEED,SEEDS,SETUP,TASKS,OUT,CACHE,Path,read,sha,publish,table,np,
    ArgumentParser,monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SPEC,labels,inventory,
    ground,history,posterior,training,stats,moved,current,role,brier,vote,load,prior,METHODS,
    REPRESENT,STAGES,PROPOSALS,AGENTS,LEAD,DEFAULT,MODEL,periods,subject,paths,ordered,effect,
    file,credit,pos,EPS,AUTO,MIN)
from value_trials import strict,absent,freeze,review_calibration
from value_revelation import reach
import value_appraise,value_revelation,value_bottleneck

TRIAL='backcast'
RULES=('verified','proper','forecast','event','witness')
SCENES=('regular','keep','pay','force','mask','wide')


def metrics(rows):
    support=sum(r['proxy']['n']for r in rows)
    gain=sum(r['proxy']['g']for r in rows)
    base=sum(r['proxy']['den']for r in rows)
    r2=gain/max(EPS,base)if support>=MIN else 0.
    data=[r['forecast']for r in rows]
    n=sum(v['n']for v in data)
    total=sum(v['g']for v in data)/max(n,1)
    f=sum(v['f']*v['n'] for v in data)/max(n,1)
    signs=[]
    for key in ('-1','1'):
        count=sum(v['bands'][key]['n']for v in data)
        g=sum(v['bands'][key]['g']for v in data)
        signs.append(g>0. and count>=MIN//2)
    return dict(n=n,skill=r2,profit=total,f=f,signs=signs)


def price(d,rule):
    score=max(d['skill'],0.)
    positive=max(d['profit'],0.)
    if rule=='verified':return positive*score if d['f']>0. else 0.
    if rule=='proper':return positive*score
    if rule=='forecast':return positive if d['f']>0. else 0.
    if rule=='event':return score
    if rule=='witness':return positive
    raise KeyError(rule)


@lru_cache(4096)
def preference(t,s,path,view,method,rule):
    hist=credit(s)[t]
    options=paths(t,path)
    values=[]
    for name,j,index in options:
        key=pos(name,path if path in AUTO else j,view,method)
        info=metrics([d['metrics'][key]for d in hist if key in d['metrics']])
        fee=price(info,rule)
        values.append((fee,name,j,info))
    if not values:return None
    return max(values,key=lambda a:(a[0],a[3]['profit'],a[3]['skill']))


def delivery(z,idx,proposed,observed,delta):
    assert not np.any((idx<0)&observed)and not np.any(delta[~observed])
    p=moved(z['p'],delta)
    def rep(q):return np.broadcast_to(q,z['pred'].shape).copy()
    item=dict(p=p,pred=posterior(z,p),observed=rep(observed),request=rep(idx),
              step=np.max(abs(p-z['p']),axis=-1),asked=rep(proposed))
    strict(z,item)
    return item


def action(t,s,path=LEAD,rule='verified',scene='regular',view=DEFAULT,method=MODEL,
           chosen=None,match=None):
    z,d=load(t,s)
    choice=preference(t,s,path,view,method,rule)if chosen is None else chosen
    if choice is None:return absent(z)
    fee,key,doc,info=choice
    proposal=ordered(t,s,path,doc,len(z['ix']))
    eligible=reach(z)if scene!='wide'else np.ones(len(proposal),bool)
    ask=proposal>=0
    query=(eligible if scene in ('force','pay')or fee>0. else np.zeros_like(ask))if match is None else match
    idx=np.where(query&ask,proposal,-1)
    obs,ready,v,_=effect(z,d,idx,key,view,method)
    keep=ready
    if scene not in ('force','keep'):
        sign=role(z,v)
        keep=ready&np.where(sign<0,info['signs'][0],info['signs'][1])&(sign!=0)
    if scene=='mask':keep=np.zeros_like(ready)
    return delivery(z,idx,ask,obs,np.where(keep[:,None],v,0.))


def alternative(t,s,choice,src):
    if choice is None:return None
    fee,key,j,info=choice
    packet=ground()[t][key.split('/',1)[1]][LEAD]
    return (fee,key,packet[src]if src in ('statistical','semantic')else j,info)


def suite(t,s):
    z,_=load(t,s)
    def decide(*args,**kw):return action(t,s,*args,**kw)
    out={'routine':absent(z),'agent':decide()}
    chosen=preference(t,s,LEAD,DEFAULT,MODEL,'verified')
    mask=out['agent']['request'][0]>=0
    for p in AGENTS:
        if p!=LEAD:out[p]=decide(p)
        if p in ('statistical','semantic','target','history'):
            out[p+'_matched']=decide(p,chosen=alternative(t,s,chosen,p),match=mask)
        out[p+'_proper']=decide(p,'proper')
    for r in RULES[2:]:out[r]=decide(LEAD,r)
    for scene in SCENES[1:]:out[scene]=decide(scene=scene)
    for method in METHODS[1:]:
        out[method]=decide(method=method)
        out[method+'_matched']=decide(LEAD,method=method,chosen=chosen,match=mask)
    out['windows']=decide(view='windows')
    out['strong']=decide('statistical',view='windows')
    return out


def settings(s):
    return dict(fit=sha(file(s)),values=sha(prior(s)),seed=SEED,seeds=list(SEEDS),
        program=sha(Path(__file__)),helpers=[sha(Path(m.__file__))for m in
          (value_appraise,value_bottleneck,value_revelation)],training=list(periods(s)),
          candidates=list(AGENTS),prediction=MODEL,fields=DEFAULT,limit=1)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=STAGES)
    s=cli.parse_args().stage
    freeze(TRIAL,s,settings(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
