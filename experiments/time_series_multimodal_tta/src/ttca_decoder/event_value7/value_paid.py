"""One reader and one price for every issue type. Learn evidence extent and query value separately."""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_tuition import (history_,ledger,STYLES,SCENE,LABELS,METHOD,STYLE,MAIN,AUTO,BASIS)
import value_tuition

TRIAL='edition'
SPEND=SCENE.parent/'purchases'
RULE='replicate'
READ='response'
MODES=('trigger','extent','adapt')
PRICES=('replicate','proper','timing','precision','utility','conservative','reliable')
WINDOW='adapt'
SOURCE='calendar'


def fee(hist,price):
    gain=hist['g']
    if price=='utility':return np.ones_like(gain)
    ok=gain>EPS
    if price in ('replicate','timing','reliable'):
        ok&=(hist['pair']>EPS)&(gain>hist['old']+EPS)
        gain=np.minimum(gain,hist['pair'])
    if price in ('replicate','precision','reliable'):ok&=hist['f']>EPS
    if price=='reliable':ok&=hist['fix']>hist['harm']
    if price=='conservative':ok&=(hist['first']>EPS)&(hist['last']>EPS)
    if price not in PRICES:raise ValueError(price)
    return np.where(ok,gain/(1.+np.sqrt(hist['v'])),0.)


def select(t,s,v,w,style,rule,inc,force=False,omit=False):
    bids=[];d=load(t,s);z=base(t,s,inc)
    original=None
    if omit:
        new=additional();original=np.array([m['name']not in new for m in tickets(t)[0]])
    for mode in TYPES:
        c,mu,theta,a,b=pre(z,d,v,mode,style)
        hist=history_(t,s,v,mode,style)
        score=fee(hist,rule)*(abs(theta)>EPS)
        if original is not None:score*=original
        if w not in ('adapt',mode):score*=0.
        value_=np.ones_like(mu)if force else prior_value(z,c,mu,a,b)
        bids.append(value_*score)
    return np.hstack(bids)


@lru_cache(320)
def sale(t,s,v,w,style,rule,inc,force=False,omit=False):
    scores=select(t,s,v,w,style,rule,inc,force,omit)
    return np.where(scores.max(1)>EPS,scores.argmax(1),-1)


def index(t,s,v,w,style,rule,inc,keep,budget,force,omit):
    if keep is not None:return keep['request'][0],keep['asked'][0],True
    ids=sale(t,s,v,w,style,rule,inc,force,omit)
    pay=ids>=0
    if budget is None:return ids,pay,True
    # Force a paid lookup on every assigned clock, preserving the writer's decision to retain the prior.
    issued=budget['request'][0]>=0
    fallback=sale(t,s,v,w,style,'utility',inc,True,omit)
    supplement=np.where(fallback>=0,fallback,budget['request'][0])
    return np.where(issued,np.where(pay,ids,supplement),-1),issued,pay


@lru_cache(68)
def outcome(t,s,v,mode,style,inc,channel):
    return response_(t,s,v,mode,style,inc,channel)


def apply(t,s,v,style,inc,post,channel,ids,asked,use):
    z=base(t,s,inc);d=load(t,s);c=d['focus']
    n=len(c)
    changed=np.zeros_like(z['pred'],float);observed=np.zeros(len(ids),bool)
    top,other=current(z)
    for mi,mode in enumerate(TYPES):
        rows=np.flatnonzero((ids>=0)&(ids//n==mi))
        if not len(rows):continue
        j=ids[rows]%n
        step,seen,x=outcome(t,s,v,mode,style,inc,channel)
        r=history_(t,s,v,mode,style)
        authorized=seen[rows,j]
        # The naive control intentionally ignores the incumbent, hence it is shared by seeds.
        if step.ndim==2:
            assert channel=='naive'
            step=np.broadcast_to(step,(len(SEEDS),*step.shape))
        chosen=step[:,rows,j]
        hit=x[rows,j]>0.
        agrees=(chosen.mean(0)>0.)==(top[rows]==c[j])
        observed[rows]=authorized
        if post=='response':ok=np.where(hit,r['yes'][j],r['no'][j])>EPS
        elif post=='direction':ok=np.where(agrees,r['agree'][j],r['disagree'][j])>EPS
        elif post=='open':ok=np.ones(len(rows),bool)
        elif post=='confirm':ok=agrees
        elif post=='only_hit':ok=hit
        elif post=='only_miss':ok=~hit
        else:raise KeyError(post)
        changed[:,rows]=np.where(authorized&ok,chosen,0.)
    q=posterior_(z['p'],c[ids%n],np.where(use,changed,0.))
    def rep(a):return np.broadcast_to(a,z['pred'].shape).copy()
    r=dict(p=q,pred=posterior(z,q),request=rep(ids),asked=rep(asked),observed=rep(observed),
           step=np.max(abs(q-z['p']),-1))
    strict(z,r)
    return r


def choose(t,s,v=MAIN,w=WINDOW,style=STYLE,price=RULE,inc=SOURCE,post=READ,channel='normal',keep=None,
           budget=None,force=False,omit=False,retain=False):
    z=base(t,s,inc)
    if t not in informative()or not len(tickets(t)[0])or (retain and t not in legacy()):return absent(z)
    ids,asked,use=index(t,s,v,w,style,price,inc,keep,budget,force,omit)
    return apply(t,s,v,style,inc,post,channel,ids,asked,use)


def suite(t,s):
    def play(*args,**kwargs):return choose(t,s,*args,**kwargs)
    agent=play();auto=play(AUTO)
    out={key:absent(base(t,s,key))for key in ['routine','complete',SOURCE]}
    out['agent']=agent
    for v in ALL:
        if v==MAIN:continue
        out[v]=play(v)
        if v=='matched':continue
        out['same_'+v]=play(v,keep=agent)
        out['equal_'+v]=play(v,budget=agent)
        out['raw_same_'+v]=play(v,keep=agent,post='open')
    for channel in ['hidden','previous','strict','excerpt','invert','naive']:out[channel]=play(keep=agent,channel=channel)
    for post in ['open','direction','confirm','only_hit','only_miss']:out['post_'+post]=play(keep=agent,post=post)
    out['on_auto']=play(keep=auto)
    out['match_auto']=play(budget=auto)
    for key,v in [('agent',MAIN),('auto',AUTO)]:
        for which in ['routine','complete']:out[key+'_on_'+which]=play(v,inc=which)
        for mode in TYPES:out[key+'_'+mode]=play(v,w=mode)
        for rule in PRICES:
            if rule!=RULE:out[key+'_'+rule]=play(v,price=rule)
        out[key+'_unconditional']=play(v,force=True,post='open',price='utility')
        out[key+'_force']=play(v,force=True)
        out[key+'_signed']=play(v,style='signed')
        out[key+'_without_new']=play(v,omit=True)
        out[key+'_restricted']=play(v,retain=True)
    return out


def settings(s):
    return dict(code=sha(Path(__file__)),input=sha(costed(s)),proposals=sha(ledger(s)),base=sha(snapshot(CALENDAR,s)),
          original=sha(snapshot(FOLLOW,s)),variables=[RULE,READ,WINDOW,STYLE,MAIN,AUTO,SOURCE],
          helpers=[sha(Path(m.__file__))for m in (value_swap,value_tuition)],seed=SEED,seeds=list(SEEDS))


def reader(arm):
    if arm in ALL:return arm
    for name in ('raw_same_','equal_','same_'):
        if arm.startswith(name):return arm[len(name):]
    return AUTO if arm.startswith('auto_')else MAIN


def audit(s):
    f=SPEND/s/'complete.json';source=snapshot(TRIAL,s)
    if f.exists():assert read(f)['source']==sha(source);return
    rows=[]
    for t in TASKS:
        pack=result(TRIAL,t,s);meta,issues=tickets(t);z=base(t,s)
        d=load(t,s);width=len(meta)
        for arm in pack['arms']:
            v=reader(arm);a=pick(pack,arm)
            for i in np.flatnonzero(a['request'][0]>=0):
                idx=int(a['request'][0,i]);r=meta[idx%width]
                j=str(r['receipt']);origin=d['pre'if arm=='previous'else'ix'][i]
                stamp=int(issues[j+'_sent'][origin]);ref=issues[j+'_refs'][origin]
                tokens=r['choices'][v];active=int(a['step'][:,i].max()>0)
                hit=bool(a['observed'][0,i])
                if hit:assert tokens and ref and 0<stamp<z['times'][i]
                rows.append(dict(task=t,arm=arm,i=i,id=z['ids'][i],request=idx,reader=v,style=TYPES[idx//width],
                    topic=r['topic'],focus=r['focus'],terms=' '.join(r['tags'][k]for k in tokens),
                    cut=z['times'][i],issued=stamp,hash=ref,seen=int(hit),changed=active))
    publish(f,dict(source=sha(source),log=table(f.with_suffix('.csv'),rows),utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);s=p.parse_args().stage
    freeze(TRIAL,s,settings(s),suite,False);audit(s)
    if s=='cal':review_calibration(TRIAL)
