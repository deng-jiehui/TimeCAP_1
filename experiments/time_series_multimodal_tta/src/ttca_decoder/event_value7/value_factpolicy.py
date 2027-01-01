"""Choose an evidence question from prior feedback, then apply one common response for the visible record."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,CACHE)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_purchasestudy import TRIAL as STUDY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_invoice import TRIAL as PAIR,ROOTPAY,TESTS,FACTOR,STRONG
from value_topicviews import (ALL,USUAL,DESK,CROWD,DIGITS,PLAIN,load as topics,mark as searched,press,
                panel,stemming,match,open_terms)
from value_streamtext import verify as word_index,MARK as INDEX
from value_speechbank import articles,SIGN as RELEASES,signature
from value_forumposts import connection
from value_skills import logits
from scipy.special import softmax
from itertools import combinations,chain,product
from hashlib import sha256
import csv,re,json
import value_assimilate,value_trials,value_invoice,value_topicviews,value_streamtext,value_actionloss
from value_exposure import (profile,identify,context,action,EQUAL,DIRECT,CELLS,LOCK as WITNESSES)
from value_leadjudge import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,MODEL_CACHE)
import value_exposure,value_leadjudge
from datetime import datetime,timezone
from value_samecopy import (ROOT,WIDTH,load as archive,manifest,signed,survey,ANGLE,TEXT,EMBARGO,FIT)
from value_pairs import align,reference as interval,save_summary,REPS,BLOCKS,time_blocks,evaluator,CLOCK
from value_data import matrices
from value_factorials import comparisons
import value_samecopy,value_pairs,value_factorials
from value_actionloss import partitions
from value_seek import write,request,w
from value_recipe import verify as extract
from value_beats import REMARKS
from value_speechbank import BLOCK as STOP
from value_briefing import good as allowed
from value_topicviews import clean_terms
import value_beats,value_seek,value_recipe,value_briefing
from value_factbrief import (LESSON,AREA,VOID,SHIFT,SUPERVISED,METHODS as RECIPES,
        PHASES_ as GENERATORS,OBSERVE,REVERSE,LITERAL,briefs,config as recipe,jobs,answers,ticket)
from value_topicviews import issued,participants
from value_copyspace import (stamp as atlas,unpack,collect,comments,storage,vi,narrow,wide,META,vec_sig)
from value_index import query as encode_ask
from value_samecopy import WIDTH,HIDDEN as PRIVATE
import value_factbrief,value_copyspace,value_samecopy
from value_factshelf import (PLACE,STYLES,STAT,BROAD,PHRASING,questions,observed,
               raw as texts_,embed,embedded as proof,mark as located,vectors as memory,
               FEATURES,STAGES,encode_ask)
import value_factshelf
from value_oppose import COMPILE,confirmed,decisions,OLD as BEFORE,FINAL as AFTER
from value_corpusfit import isolate,score,aggregate,MINIMUM
from value_commonread import PENALTY
import value_oppose,value_corpusfit,value_commonread
from value_factbasis import (REPAIRED,FIRST,OPEN,GENERIC,AGE,TOLD,BLIND,MODES,DOMAIN,note as tagged,
                signals,STREAMS,basis,difference,transform)
from value_purchases import weights,value,ENOUGH
import value_factbasis,value_purchases

ACTOR='adaptive'
AUTO='automatic'
LARGEST='pooled'
SAME='same_service'
DIRECT='subject'
REFINE='language'
ZERO='skip'
BASIC='basic'
PERMUTED='permuted'
NO_REJECT='no_reject'
FORCE='always'
TIME='time'
CONDITIONED='separate'
MASK='masked'
TRIAL='factpolicy'
POLICIES=(ACTOR,AUTO,LARGEST,SAME,DIRECT,REFINE,BASIC,PERMUTED,NO_REJECT,FORCE,TIME,CONDITIONED,MASK)
WHO=DOMAIN/'policies'
SCALE=1.e-9


def estimated(t,s,mode,z):
    m=signals(t,TRAIN,mode);p=z['p'].mean(0);qq=questions(t)
    assert m['end'].max()<z['times'].min()
    w=weights(p,m['prob'])
    fixed,raw=value(m['brier'],m['net'],m['active'],np.ones_like(w))
    each,local=value(m['brier'],m['net'],m['active'],w)
    prior=np.sqrt(np.maximum(0.,fixed*each))
    return dict(raw=raw,regular=fixed,local=local,earned=prior,weights=w,memo=m,questions=qq,p=p)


def choose(meta,method,force=False):
    n=len(meta['p']);candidates=defaultdict(list);q=meta['questions']
    for j,item in enumerate(q):
        if item['status']=='search'and item['method']==method:candidates[item['idx']].append(j)
    if not candidates:return np.full(n,-1,int)
    # Average over the two formulations. Only after that may a wording be picked.
    topics=[];reservations=[];credit=meta['earned']
    for group,ids in sorted(candidates.items()):
        p=meta['p'][:,q[ids[0]]['aim']]
        active=credit[:,ids]
        chosen=np.asarray(ids)[active.argmax(1)]
        utility=np.sqrt(p*(1-p))*active.mean(1)
        if force:utility=np.where(utility>EPSILON,utility,SCALE*.01*np.tanh(meta['local'][:,ids].mean(1)))
        topics.append(utility);reservations.append(chosen)
    rows=np.arange(n)
    index=np.stack(topics).argmax(0)
    ticket_=np.stack(reservations)[index,rows]
    if force:return ticket_
    return np.where((credit[rows,ticket_]>EPSILON)&(np.stack(topics).max(0)>EPSILON),ticket_,-1)


def ranked(meta,allowed,current=None,force=False):
    # Use pooled feedback alone even when eligibility is matched to the actor.
    q=meta['questions'];n=len(meta['p'])
    out=np.full(n,-1,int)
    keep=sorted([j for j,row in enumerate(q)if row['method']in allowed and row['status']=='search'],
            key=lambda j:(-meta['regular'][0,j],-meta['raw'][0,j],j))
    for i in range(n):
        if current is not None and current[i]<0:continue
        for j in keep:
            if current is not None and q[j]['service']!=q[current[i]]['service']:continue
            if force or meta['regular'][i,j]>EPSILON:out[i]=j
            break
    return out


def substituting(meta,order,role=None,source=None):
    q=meta['questions']
    items={(v['idx'],v['method'],v['source']):int(j)for j,v in enumerate(q)}
    out=np.full(order.shape,-1,int)
    for i in np.flatnonzero(order>=0):
        a=q[order[i]]
        key=(a['idx'],role or a['method'],source or a['source'])
        j=items[key]
        if q[j]['status']=='search':out[i]=j
    return out


def plan(meta):
    request_=choose(meta,SUPERVISED)
    config_={ACTOR:request_,AUTO:ranked(meta,(STAT,BROAD)),LARGEST:ranked(meta,STYLES),
          SAME:ranked(meta,STYLES,request_,True),DIRECT:substituting(meta,request_,source=OBSERVE),
          REFINE:substituting(meta,request_,source=LITERAL),
          BASIC:substituting(meta,request_,role=VOID),PERMUTED:substituting(meta,request_,role=SHIFT),
          NO_REJECT:request_,FORCE:choose(meta,SUPERVISED,True),TIME:request_,
          CONDITIONED:choose(meta,VOID),MASK:request_}
    assert tuple(config_)==POLICIES
    for k in (SAME,DIRECT,REFINE,BASIC,PERMUTED):
        x=config_[k];ids=np.flatnonzero(x>=0)
        assert np.all(request_[ids]>=0)
        for i in ids:assert meta['questions'][x[i]]['service']==meta['questions'][request_[i]]['service']
    return config_


def filter_return(h,weights_,stream,move,rows,tags):
    """No query identity in adoption. Count each different receipt only once per earlier date."""
    n=len(move);k=move.shape[-1]
    out=np.zeros(n,bool)
    if not n:return out
    relevant=np.flatnonzero(np.asarray([v['service']==stream for v in tags['questions']]))
    issued=tags['code'][h['ix']];episodes=[];indices=[];multiplier=[]
    for i in range(len(h['cut'])):
        items={}
        for j in relevant:
            if h['active'][i,j]:items.setdefault(issued[i,j],j)
        for j in items.values():
            episodes.append(i);indices.append(j);multiplier.append(1./len(items))
    if not episodes:return out
    a=np.array(episodes);b=np.array(indices)
    old=h['delta'][a,b]
    assert old.shape==(len(a),k)
    # Chunking bounds peak memory without coupling co-batched predictions.
    for lo in range(0,n,64):
        sl=slice(lo,lo+64)
        support=(move[sl]@old.T)>EPSILON
        w=weights_[rows[sl]][:,a]*support*np.array(multiplier)
        total=w@h['brier'][a,b];hard=w@h['net'][a,b]
        seen=support@np.array(multiplier)
        out[sl]=(seen>=ENOUGH)&(total>EPSILON)&(hard>=-EPSILON)
    return out


@lru_cache(14)
def labels(t):
    return dict(code=observed(t,TRAIN)['code'],questions=questions(t))


def outcome(t,s,mode,name,order,z,meta):
    choice=meta['questions']
    u=signals(t,s,AGE if name==TIME else mode)
    np.testing.assert_array_equal(u['ids'],z['ids'])
    n=len(order);ask=order>=0
    step=np.zeros_like(z['p'][0]);seen=np.zeros(n,bool);usable=seen.copy()
    cost=np.zeros(n,int);stamp=np.full(n,'',dtype='U64')
    ii=np.flatnonzero(ask)
    if len(ii):
        selected=(ii,order[ii])
        seen[ii]=u['hit'][selected]
        usable[ii]=u['active'][selected]
        cost[ii]=u['cost'][selected]
        step[ii]=u['delta'][selected]
        stamp[ii]=observed(t,s)['code'][selected]
    assert np.array_equal(seen,cost>0)and np.array_equal(seen,stamp!='')
    if name==MASK:step[:]=0.
    elif name not in (NO_REJECT,TIME):
        for stream in STREAMS:
            q=np.asarray([i for i in np.flatnonzero(usable)if choice[order[i]]['service']==stream],int)
            if not len(q):continue
            ok=filter_return(meta['memo'],meta['weights'],stream,step[q],q,labels(t))
            step[q[~ok]]=0.
    v=delivery(z,order,ask,seen,step);strict(z,v)
    changed=np.any(v['pred']!=z['pred'],axis=0)
    adopted=(v['step']>0.).any(0)
    proof=dict(task=t,mode=mode,arm=name,n=n,asked=int(ask.sum()),found=int(seen.sum()),
        without=int((~ask).sum()),miss=int((ask&~seen).sum()),unavailable=int((seen&~usable).sum()),
        retained=int((seen&~adopted).sum()),adopted=int(adopted.sum()),changed=int(changed.sum()),
        spent=int(cost.sum()),press=sum(int(choice[order[i]]['service']==DESK)for i in ii))
    return v,stamp,proof


def config(s,mode):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),mode=mode,stage=s,min_exposures=ENOUGH,
       proposals=sha(tagged(TRAIN,mode)),post=sha(tagged(s,mode)),time=sha(tagged(s,AGE)),
       decisions=sha(Path(value_purchases.__file__)),shared=sha(Path(value_factbasis.__file__)))


def suite(t,s,mode):
    z=origin(t,s,PRIMARY);meta=estimated(t,s,mode,z)
    orders=plan(meta)
    f=WHO/s/mode/(t+'.json')
    q=WHO/s/mode/(t+'_orders.json')
    source=dict(code=config(s,mode),intent={k:v.tolist()for k,v in orders.items()})
    if q.exists():assert read(q)==source
    else:publish(q,source)
    out={k:absent(origin(t,s,k))for k in (PRIOR,PRIMARY)}
    audit_=[];book={};prior={}
    for key,a in orders.items():
        y,token,check=outcome(t,s,mode,key,a,z,meta)
        book[key]=token
        check['same_as_agent']=int(((token==book[ACTOR])&(token!='')).sum())
        if key not in (MASK,NO_REJECT,TIME):
            for i in np.flatnonzero(token!=''):
                old=prior.setdefault((int(i),token[i]),y['p'][:,i])
                np.testing.assert_allclose(old,y['p'][:,i],atol=1.e-12,rtol=0.)
        if key==MASK:np.testing.assert_array_equal(z['p'],y['p'])
        out[key]=y;audit_.append(check)
    plan_=dict(spec=config(s,mode),origin=sha(q),rows=audit_)
    if f.exists():assert read(f)==plan_
    else:publish(f,plan_)
    return out


def trial(mode):return TRIAL+'_'+mode


def run(s,mode):
    name=trial(mode)
    freeze(name,s,config(s,mode),lambda t,j:suite(t,j,mode),False)
    rows=[];files={}
    for t in TASKS:
        q=WHO/s/mode/(t+'.json');r=read(q)
        assert r['spec']==config(s,mode)and r['origin']==sha(q.parent/(t+'_orders.json'))
        rows.extend(r['rows']);files[t]=sha(q)
    f=WHO/s/mode/'complete.json'
    m=dict(source=sha(snapshot(name,s)),files=files,table=table(f.with_suffix('.csv'),rows))
    if f.exists():assert read(f)==m
    else:publish(f,m)
    if s==CLOSE:review_calibration(name)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    a=p.parse_args()
    for m in a.modes:run(a.stage,m)
