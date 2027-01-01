"""Learn what to ask from *different answers* with a fixed evidence reader and a no-purchase action."""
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
from value_actionloss import partitions,control
from value_pagefit import gain as regression
from value_speechbank import BLOCK as STOPWORDS
import value_pagefit
from value_commonread import (AGE,WORDS,LEARNED,SEMANTIC,FULL,SOFT,RESIDUAL,BASIC,NEURAL,NAMES,
     PENALTY,SMALL,NEUTRAL,PLAN,approval,prior_log,propose,label)
import value_commonread
from value_samecopy import public as collect,social as comments,HIDDEN as PRIVATE
from value_precursor import vi,storage,Vectors,META,DB
from value_index import signature as vec_sig
from value_exposure import LOCK as FORENSIC
import value_index,value_precursor
from value_copyspace import (vectors,bound as embedded,stamp as index_map,SHORT,LONG,
           narrow,wide,unpack,FEATURES,eligible)
import value_copyspace
from value_corpusfit import (MEAN,SAMPLED,BOTH as SCHEMAS,CENTER,MINIMUM,aggregate,samples,
    isolate,score,learn,audit)
from value_purchases import (plans,paired,weights,value,schedule,act,RAW,WRITTEN,BETTER,SEPARATE,
      AUTO,DYNAMIC,COLD,DIRECT as TAUGHT,OLDER as COLD_DRAFT,ENOUGH,POST,FREE,SHUFFLED)
import value_corpusfit,value_purchases
from value_copyroll import (note as rollout,load as reply,SCHEMA,HOME)
import value_copyroll

TRIAL='distinct'
NEW='adaptive'
STATIC='pooled'
CONTROL='same_dates'
SERVICE='same_service'
ORDINARY='conditional'
SKIP='no_extra'
NO_POST='accept_all'
FROZEN='always'
BLANK='blank'
TOPIC='subject'
REWRITE='language'
COLD_PAIR='plain'
RECENT='displaced'
RECORDED=(NEW,STATIC,CONTROL,SERVICE,ORDINARY,NO_POST,FROZEN,BLANK,TOPIC,REWRITE,COLD_PAIR,RECENT)
AREA=HOME/'selection'


def training_feedback(t,s,z):
    h=reply(t,TRAIN)
    assert h['end'].max()<z['times'].min()
    cases,keys,_=topics(t,TRAIN)
    # A readout is common to the services; no current query result or coverage is accessible here.
    valid=[r for r in cases if r['family']in TEXT]
    memo=h|dict(hits=h['hit'])
    profile_=dict(keys=keys,cases=valid,memo=memo)
    return profile_,plans(profile_,z)


def referenced(h,meta):
    # Matched on date and service, the older strongest static choice is a policy comparator.
    # Duplicate answers must have identical probabilities and loss no matter which question led to them.
    m=h['memo'];eligible_=sorted(set(r[PLAIN]for r in h['cases']))
    ret=m['brier'];net=m['net']
    ref=np.full(len(h['keys']),-1,int)
    for i in eligible_:
        valid=[j for j in eligible_ if h['keys'][j]['channel']==h['keys'][i]['channel']]
        ref[i]=max(valid,key=lambda j:(meta[AUTO][0,j],meta['global_gain'][0,j],-j))
    yes=ref>=0
    same=m['raw']==m['raw'][:,ref]
    different=(~same)&yes[None]
    gap=ret-ret[:,ref];shift=net-net[:,ref]
    assert np.max(abs(gap[:,yes][same[:,yes]]),initial=0.)<1.e-10
    assert not np.any(shift[:,yes][same[:,yes]])
    gap=np.where(different,gap,0.)
    shift=np.where(different,shift,0.)
    return ref,different,gap,shift


def benefit(h,meta):
    ref,different,gap,shift=referenced(h,meta)
    wg=meta['w']
    # The conditioning kernel is normalized to unit mean. It may emphasize closures and failed attempts.
    avg=(wg@gap)/np.maximum(1.,wg.sum(1,keepdims=True))
    margin=(wg@shift)/np.maximum(1.,wg.sum(1,keepdims=True))
    joint=np.sqrt(np.maximum(0.,avg*gap.mean(0)))
    positive=(avg>EPSILON)&(gap.mean(0)>EPSILON)&(margin>=-EPSILON)&(shift.sum(0)>=-EPSILON)
    known=different.sum(0)>=SMALL
    supported=positive&known[None]
    boost=np.where(supported,joint*len(gap),0.)
    return ref,boost,different


def safe_selection(h,meta):
    # The common response is fitted without the action name. Training choice still uses paid history.
    ref,gain,changed=benefit(h,meta)
    base=meta[DYNAMIC]
    adjusted=np.where(base>EPSILON,base+gain,0.)
    new=meta|{DYNAMIC:adjusted}
    result_=schedule(h,new)
    return result_,new,ref


def alternative(h,meta,policy):
    q,topic,worth=policy
    live=q>=0
    ref=np.full(q.shape,-1,int)
    choices=paired(h['cases'])
    if len(choices):
        for i in np.flatnonzero(live):
            types=np.array([h['keys'][j]['channel']==h['keys'][q[i]]['channel']for j in choices[:,0]])
            x,y,aim,_=choices[types].T
            p=meta['p'][i,aim]
            v=np.sqrt(p*(1-p))*(.25+np.minimum(meta['available'][x],meta['available'][y]))
            ref[i]=x[int(v.argmax())]
    assert np.array_equal(ref>=0,live)
    return ref,topic,worth


def policy(h,meta,n):
    if not h['cases']:
        empty=np.full(n,-1,int)
        return {a:(empty,empty,np.zeros(n))for a in RECORDED}
    agent,priced,ref=safe_selection(h,meta)
    a,b,c=agent;live=a>=0
    same=schedule(h,meta,policy=AUTO,matched=a,scope=SEPARATE)
    assert np.array_equal(same[0][live],ref[a[live]])
    simple=schedule(h,meta)
    # Restrict the forced request to the same learned rule. Only the stop action is suppressed.
    sets={NEW:agent,STATIC:schedule(h,meta,policy=AUTO),CONTROL:schedule(h,meta,policy=AUTO,matched=a),
          SERVICE:same,ORDINARY:simple,NO_POST:agent,FROZEN:schedule(h,priced,forced=True),BLANK:agent,
          TOPIC:schedule(h,priced,word=RAW,matched=a),REWRITE:schedule(h,priced,word=WRITTEN,matched=a),
          COLD_PAIR:alternative(h,meta,agent),RECENT:schedule(h,meta,policy=SHUFFLED,matched=a)}
    for k in (SERVICE,CONTROL,NO_POST,BLANK,TOPIC,REWRITE,COLD_PAIR,RECENT):
        assert np.array_equal(sets[k][0]>=0,a>=0)
    return sets


def turn(t,s):
    z=origin(t,s,PRIMARY);h,meta=training_feedback(t,s,z)
    # Seal all candidate indices before reading any of the current material.
    rules=policy(h,meta,len(z['ids']))
    f=AREA/s/(t+'_intents.json')
    spec=dict(plan=config(s),ids=digest(z['ids'].tolist()),rules={k:v[0].tolist()for k,v in rules.items()})
    if f.exists():assert read(f)==spec
    else:publish(f,spec)
    future=reply(t,s)
    np.testing.assert_array_equal(future['ids'],z['ids'])
    left,right,_=topics(t,s)
    assert [(q['channel'],q['words'],q['side'])for q in right]==[
            (q['channel'],q['words'],q['side'])for q in h['keys']]
    evidence=dict(hit=future['active'],bill=future['cost'])
    x=h|dict(evidence=evidence,moves=future['delta'])
    out={k:absent(origin(t,s,k))for k in (PRIOR,PRIMARY)}
    rows=[];receipts={}
    for name,intent in rules.items():
        v,detail=act(z,x,meta,intent,post=FREE if name==NO_POST else POST,
                material='none'if name==BLANK else 'actual')
        strict(z,v);out[name]=v
        if name==BLANK:
            np.testing.assert_array_equal(v['p'],z['p']);np.testing.assert_array_equal(v['pred'],z['pred'])
        asked=intent[0]>=0
        present=v['observed'][0]
        keep=(v['step']==0.).all(0)
        changed=(v['pred']!=z['pred']).any(0)
        paid=detail['cost']
        confirm=np.flatnonzero(asked)
        channels=[h['keys'][intent[0][i]]['channel']for i in confirm]
        chosen=np.full(len(asked),-1,int)
        idx=np.flatnonzero(present)
        chosen[idx]=future['raw'][idx,intent[0][idx]]
        receipts[name]=chosen
        rows.append(dict(task=t,arm=name,n=len(asked),asked=int(asked.sum()),present=int(present.sum()),
             skipped=int((~asked).sum()),miss=int((asked&~present).sum()),rejected=int((present&keep).sum()),
             moved=int((~keep).sum()),changed=int(changed.sum()),paid=int(paid.sum()),
             press=int(channels.count(DESK)),discussion=int(channels.count(CROWD)),
             same_receipt=int((present&(chosen==receipts[NEW])).sum())))
    target=AREA/s/(t+'.json')
    meta_=dict(spec=config(s),request=sha(f),counts=rows)
    if target.exists():assert read(target)==meta_
    else:publish(target,meta_)
    return out


def config(s):
    return dict(code=sha(Path(__file__)),logs=sha(rollout(TRAIN)),priced=sha(rollout(s)),seed=SEED,
         seeds=list(SEEDS),phase=s,min_distinct=SMALL,source=sha(Path(value_purchases.__file__)),
         signals=sha(Path(value_copyroll.__file__)),reference=sha(snapshot(STUDY,s)))


def budget(s):
    f=AREA/s/'complete.json';rows=[];sources={}
    for t in TASKS:
        file=f.parent/(t+'.json');rec=read(file)
        assert rec['spec']==config(s)and rec['request']==sha(f.parent/(t+'_intents.json'))
        sources[t]=sha(file);rows.extend(rec['counts'])
    cfg=dict(trial=sha(snapshot(TRIAL,s)),sources=sources,table=table(f.with_suffix('.csv'),rows))
    if f.exists():assert read(f)==cfg
    else:publish(f,cfg)
    for name in RECORDED:
        print(name,*(sum(r[k]for r in rows if r['arm']==name)
            for k in ('asked','present','rejected','moved','changed','paid','same_receipt')),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES)
    s=p.parse_args().stage
    freeze(TRIAL,s,config(s),turn,False)
    budget(s)
    if s==CLOSE:review_calibration(TRIAL)
