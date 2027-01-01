"""Only buy a question if an attainable answer could matter. Every control keeps the same incumbent."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_polarity import (HOME,NOTE,signals,identity,dictionary,ORDERS,decode,presentation)
from value_subcontrast import responses as limited
from value_subevent import mark as limitedmark,MODES as CHILD
from value_rehearse import current
from value_proceeds import outcomes,KEYS
from value_foregone import profit
from value_dissent import (prior,BASES,MAIN,FITTED,GROUPS,shape,triangle,merge,read_,ledger_,
          marker as finance,FOLLOW,BILLS,EPSILON,SCALE)
import value_dissent,value_polarity,value_immediate

TRIAL='direction'
LOGS=HOME/'purchases'
BID='replicated'
CONDITION='realizable'
ACTIVE='complete'
AUTOMATIC='empirical'
ABSTAIN='side'
RULES=('proper','fresh','replicated','stable','decision','wins','both','verified')


def price(x,rule):
    possible=x['licensed']&(x['alter']>0)
    if rule=='all':return np.where(possible,x['alter']/x['size'].clip(min=1),0.)
    merit=x['g']
    profitable=merit>EPSILON
    newer=(x['paired']>EPSILON)&(x['g']>x['old']+EPSILON)
    decision=x['f']>EPSILON
    stable=x['repeated']&(x['early']>EPSILON)&(x['late']>EPSILON)
    corrected=x['fix']>x['harm']
    if rule in ('fresh','replicated','both','verified'):
        possible&=newer;merit=np.minimum(merit,x['paired'])
    if rule in ('decision','replicated','verified'):possible&=decision
    if rule in ('stable','both'):possible&=stable
    if rule in ('wins','verified'):possible&=corrected
    if rule not in RULES:raise ValueError(rule)
    return np.where(profitable&possible,merit/(1.+np.sqrt(x['v'])),0.)


def slopes(t,s,style):
    # No realization from the deployed interval. Unit signals use only training-prefix measurements.
    term=periods(s)[-1]
    z,d=load(t,term)
    if style in ('structural','oneway','contrast','single','soft','anti'):
        r=shape(t,term,'natural'if style=='single'else 'any'if style=='soft'else 'both')
        return r.transpose(1,0,2)
    beta=d['beta'];v=beta/np.maximum(EPSILON,np.ptp(beta,axis=-1,keepdims=True))
    return np.stack([v,-v])


def attainable(z,hypothetical,ids):
    # Use the actual rolling decision, including its slope and intercept, for a hypothetical one-logit answer.
    p=z['p'][:,:,None];pre=z['pred'][:,:,None,None]
    value=np.zeros((p.shape[1],len(ids)))
    for arm in hypothetical:
        q=moved(p,arm[ids])
        h=z['off'][:,:,None]+z['slope'][:,:,None]*q
        before=np.take_along_axis(h,pre,axis=-1)[...,0]
        value+=np.maximum(0.,h.max(-1)-before).mean(0)
    return value


def order(z,score,slope,condition):
    selected=np.flatnonzero(score>EPSILON);n=z['p'].shape[1]
    if not len(selected):return np.full(n,-1)
    decision=score[selected][None,:]*np.ones((n,1))
    if condition!='fixed':
        weight=attainable(z,slope,selected)
        if condition=='realizable':decision*=weight>EPSILON
        elif condition=='value':decision*=weight
        elif condition=='left':decision*=weight<=EPSILON
        else:raise ValueError(condition)
    best=decision.argmax(1)
    return np.where(decision.max(1)>EPSILON,selected[best],-1)


@lru_cache(144)
def active(t,s,style,lag):
    return read_(t,s,style,lag)


def serve(z,j,proposed,v,ok,x,post,mask):
    i=np.arange(len(j));q=j.clip(min=0)
    chosen=v[i,q].copy();a,b=current(z)
    yes=(j>=0)&ok[i,q]
    side=chosen[i,a]-chosen[i,b]
    permitted=np.ones(len(j),bool)
    if post in ('side','paired','challenge','support'):
        permitted&=np.where(side<0,x['challenge'][q],x['defend'][q])>EPSILON
        if post=='paired':permitted&=np.where(side<0,x['challenge_m'][q],x['defend_m'][q])>EPSILON
        if post=='challenge':permitted&=side<0
        if post=='support':permitted&=side>0
    elif post!='all':raise ValueError(post)
    chosen[~(yes&permitted)]=0.
    if mask:chosen[:]=0.
    return delivery(z,j,proposed,yes,chosen)


def deploy(t,s,style=MAIN,rule=BID,scene=CONDITION,post=ABSTAIN,old=0,force=None,
           keep=None,which=ACTIVE,mask=False,as_seen=None,direct=None):
    z=prior(t,s,which)
    if t not in eligible():return absent(z)
    x,defs=ledger_(t,s,style)
    if keep is None:
        score=price(x,rule)
        if direct is not None:score=direct(score,defs)
        ids=order(z,score,slopes(t,s,style),scene)
        ask=ids>=0
        valid=reach(z)if force is None else force
        j=np.where(valid,ids,-1)
    else:j=keep['request'][0];ask=keep['asked'][0]
    actual=style if as_seen is None else as_seen
    v,ok=active(t,s,actual,old)
    return serve(z,j,ask,v,ok,x,post,mask)


def suite(t,s):
    def q(*args,**opts):return deploy(t,s,*args,**opts)
    z=prior(t,s,ACTIVE);a=q()
    out=dict(routine=absent(prior(t,s,'routine')),complete=absent(z),agent=a)
    for record in FITTED:
        if record!=MAIN:out[record]=q(record)
    for ref in ('routine','complete'):
        if ref!=ACTIVE:out['agent_on_'+ref]=q(which=ref)
        out['auto_on_'+ref]=q(AUTOMATIC,which=ref)
    for key in RULES:
        if key==BID:continue
        out['agent_'+key]=q(rule=key)
        out['auto_'+key]=q(AUTOMATIC,rule=key)
    for post in ('challenge','paired','support','all'):out['post_'+post]=q(post=post)
    for scene in ('fixed','value'):
        out[scene]=q(scene=scene)
        out['auto_'+scene]=q(AUTOMATIC,scene=scene)
    out['insist']=q(rule='all',scene='fixed')
    out['forced']=q(rule='all',scene='fixed',post='all')
    out['no_evidence']=q(keep=a,mask=True)
    out['previous']=q(keep=a,old=1)
    out['all_no_veto']=q(keep=a,post='all')
    for key in ('empirical','direct','anti','single','soft'):
        out['same_'+key]=q(keep=a,as_seen=key,post='all')
    budget=a['request'][0]>=0
    out['matched_auto']=q(AUTOMATIC,force=budget,scene='fixed')
    out['matched_direct']=q('direct',force=budget,scene='fixed')
    for k,item in out.items():
        if k!='routine'and not k.endswith('_on_routine'):strict(z,item)
    return out


def spec(s):
    return dict(code=sha(Path(__file__)),issuer=sha(DONE),signed=sha(NOTE),ledger=sha(finance(s)),stage=s,
       incumbent=sha(snapshot(FOLLOW,s)),cost=sha(BILLS/s/'totals.json'),method=MAIN,rule=BID,query=CONDITION,
       evidence=ABSTAIN,timing=sha(limitedmark(s)),prior=ACTIVE,seeds=list(SEEDS),seed=SEED,
       helpers=[sha(Path(m.__file__))for m in (value_dissent,value_polarity,value_immediate)])


def log(s):
    f=LOGS/s/'complete.json'
    if f.exists():assert read(f)['input']==sha(snapshot(TRIAL,s));return
    rows=[]
    for t in TASKS:
        z,d=load(t,s);p=result(TRIAL,t,s)
        for name in p['arms']:
            a=pick(p,name)
            for i in np.flatnonzero(a['request'][0]>=0):
                j=int(a['request'][0,i]);r=d['options'][j]
                k=z['ix'][i]if name!='previous'else d['prior'][i]
                card=query(t,k,r['receipt'])
                if a['observed'][0,i]:assert card and card['ts']<z['times'][i]
                rows.append(dict(task=t,id=z['ids'][i],index=i,arm=name,j=j,source=r['code'],title=r['title'],
                       field=r['text'],issued=card['ts']if card else 0,cut=z['times'][i],id_=card['id']if card else '',
                       underlying=card['cost']if card else 0,hit=int(a['observed'][0,i]),
                       applied=int(a['step'][:,i].max()>0)))
    publish(f,dict(input=sha(snapshot(TRIAL,s)),table=table(f.with_suffix('.csv'),rows),utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);s=p.parse_args().stage
    freeze(TRIAL,s,spec(s),suite,False)
    log(s)
    if s=='cal':review_calibration(TRIAL)
