"""Charge pre-search policy learning for the *executed*, post-refusal outcomes only.

Each historical acquisition is repriced using a refusal policy trained strictly before that block.
The deployment-time reader and screening logic are unchanged. All losses include the zeros after refusal.
"""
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
from value_factpolicy import (ACTOR,AUTO,LARGEST,SAME,DIRECT,REFINE,BASIC,PERMUTED,NO_REJECT,FORCE,
     TIME,CONDITIONED,MASK,POLICIES,estimated,plan,filter_return,labels,outcome,trial)
import value_factpolicy

NAME='executed'
HOME=DOMAIN/'realized'
PAST='without_refusal_in_training'
CENTRAL=(ACTOR,AUTO,LARGEST,SAME,DIRECT,REFINE,BASIC,PERMUTED,NO_REJECT,FORCE,TIME,CONDITIONED,MASK)


def settled(h,block=UNIT):
    n=len(h['cut'])
    for start in range(0,n,block):
        later=np.arange(start,min(n,start+block))
        earlier=np.flatnonzero(h['end']<h['cut'][start])
        assert (earlier<start).all()
        yield earlier,later


def replay(h,tags):
    n,m=h['active'].shape
    keep=np.zeros((n,m),bool);support=np.zeros(n,int)
    for older,later in settled(h):
        support[later]=len(older)
        if len(older)<ENOUGH:continue
        memo={k:v[older]for k,v in h.items()}
        w=weights(h['prob'][later],h['prob'][older])
        shifts=h['delta'][later]
        for stream in STREAMS:
            menu=np.asarray([d['service']==stream for d in tags['questions']])
            i,j=np.nonzero(h['active'][later]&menu[None].astype(bool))
            if not len(i):continue
            active=filter_return(memo,w,stream,shifts[i,j],i,tags)
            keep[later[i],j]=active
    assert not np.any(keep&~h['active'])
    return keep,support


def recalibrate(meta,accepted):
    past=meta['memo'];w=meta['weights']
    assert accepted.shape==past['active'].shape and not np.any(accepted&~past['active'])
    brier=np.where(accepted,past['brier'],0.)
    net=np.where(accepted,past['net'],0.)
    fixed,raw=value(brier,net,past['active'],np.ones_like(w))
    each,local=value(brier,net,past['active'],w)
    return meta|dict(raw=raw,regular=fixed,local=local,earned=np.sqrt(np.maximum(0.,fixed*each)))


@lru_cache(64)
def trace(t,mode):
    h=signals(t,TRAIN,mode)
    return replay(h,labels(t))


def outcome_t(t,s,mode):
    z=origin(t,s,PRIMARY);baseline=estimated(t,s,mode,z)
    accepted,history_=trace(t,mode)
    revised=recalibrate(baseline,accepted)
    proposed=plan(revised);before=plan(baseline)
    q=HOME/s/mode/(t+'_intent.json')
    itinerary=dict(spec=config(s,mode),support=history_.tolist(),
       accepted=accepted.sum(0).tolist(),available=baseline['memo']['active'].sum(0).tolist(),
       labels=proposed[ACTOR].tolist(),before=before[ACTOR].tolist(),
       orders={k:v.tolist()for k,v in proposed.items()})
    if q.exists():assert read(q)==itinerary
    else:publish(q,itinerary)
    prior=result(trial(mode),t,s)
    out={k:pick(prior,k)for k in (PRIOR,PRIMARY)}
    out[PAST]=pick(prior,ACTOR)
    np.testing.assert_array_equal(before[ACTOR],out[PAST]['request'][0])
    details=[];items={}
    for name in CENTRAL:
        v,token,info=outcome(t,s,mode,name,proposed[name],z,revised)
        if name==ACTOR:
            keep=(proposed[ACTOR]==before[ACTOR])
            # No change in observation or reaction is allowed when the query was unchanged.
            for field in ('p','request','observed','pred'):
                np.testing.assert_array_equal(v[field][:,keep],out[PAST][field][:,keep])
            info['replaced']=int((~keep).sum())
        else:info['replaced']=0
        out[name]=v;items[name]=token
        info['equal_items']=int(((items[ACTOR]==token)&(token!='')).sum())
        details.append(info)
    f=HOME/s/mode/(t+'.json')
    item=dict(spec=config(s,mode),intents=sha(q),actual=details)
    if f.exists():assert read(f)==item
    else:publish(f,item)
    return out


def config(s,mode):
    return dict(code=sha(Path(__file__)),first=sha(snapshot(trial(mode),s)),observations=sha(tagged(TRAIN,mode)),
              policy=sha(Path(value_factpolicy.__file__)),mode=mode,stage=s,seed=SEED,seeds=list(SEEDS),
              temporal_width=UNIT,minimum=ENOUGH)


def label(mode):return NAME+'_'+mode


def run(s,mode):
    name=label(mode)
    freeze(name,s,config(s,mode),lambda t,j:outcome_t(t,j,mode),False)
    records=[];files={}
    for t in TASKS:
        f=HOME/s/mode/(t+'.json');meta=read(f)
        assert meta['spec']==config(s,mode)
        files[t]=sha(f);records.extend(meta['actual'])
    mark=HOME/s/mode/'complete.json'
    v=dict(trial=sha(snapshot(name,s)),files=files,table=table(mark.with_suffix('.csv'),records))
    if mark.exists():assert read(mark)==v
    else:publish(mark,v)
    if s==CLOSE:review_calibration(name)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    a=p.parse_args()
    for mode in a.modes:run(a.stage,mode)
