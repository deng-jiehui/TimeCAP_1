"""Use only settled outcomes strictly after the lessons to estimate the two rejection actions."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_vicinity import (INDEX,ROOM,load as extensions,RULES,ORIGINAL,OLDER as BUFFER,
   NAME as METAR,TFX)
from value_outreach import FILE,CASES,PLAN,plans_ as enquiries,VERSUS
from value_pagefit import (reading as existing,mark as fitted,block,rolling,old_state,before,
    HORIZONS,TRACK,CLIP as CLAMP)
from value_pageledger import revised,score,LOG
from value_sensors import merge
import value_vicinity,value_pagefit,value_pageledger,value_outreach
import value_sensors
from value_data import fixed
from collections import OrderedDict
from hashlib import sha256
import re
from value_vicinity_read import extra,full,dossier
from value_precursor import vi,query as vectorize,storage,Vectors,sqlite3,closing,META,DB
from value_voices import signature,words
from value_outreach import POINTS
import value_vicinity_read,value_precursor,value_voices
from value_leadbank import ROOT,LIST,menu,descriptive,resolved,QUESTIONS,TAKE
from value_reportcheck import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,
    write,request,w,VETO,FINISH,clean,MODEL_CACHE,opinion)
import value_relay,value_reportcheck,value_leadbank
from value_leadjudge import BODY as JUDGED,verdict,EXACT,RELATED,ANY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin as reference
from value_purchases import weights,ENOUGH
from value_pagebid import credits,worth,deliver,SCORE,SKILL,VERSIONS
import value_leadjudge,value_pagebid,value_purchases,value_firmness
from value_leadpolicy import (history_ as lessons,MARK as PAYMENT,NEW,OLD,GAP,BLANK,QUOTE,
    TRIAL as PRIOR_TRIAL,estimate as automated,candidate as place,perform as automatic_return,AUTO)
from value_recipe import verify as decode
from value_leadbank import order as rank
from itertools import permutations
import value_leadpolicy
from value_leadcourse import (STUDY,PATH,THEMES,WORDS,split,plan,pools,suggestions,MODES,BASIC,
    CONTROL,LEARN,FALSE,PHRASING,SECTIONS,name_item)
import value_leadcourse
from value_leadindex import PROOF,lookup,PAIR,PREFIX,OTHER,BUDGET
import value_leadindex

TRIAL='leadgrade'
BILL=PATH/'deliveries'
STAGE='second'
MERGED='combined'
PAIRED='both'
ATTEMPT='reopen'
REVIEW='support'
PRE='earliest'
DEFAULT='full'
COLD='exposure'
CARRY='carry'
PREDICTORS=(PRIMARY,PRIOR,INCUMBENT)


def rating(u,region):
    count=credits(u['answers'][region],u['seen'][region],VERSIONS)
    scale=np.divide(count,u['credit'][region],out=np.zeros_like(count),where=count>0.)
    earnings={k:u[NEW+'_'+k][region]*scale for k in QUOTE}
    return dict(advice=earnings,credit=count)


def scores(t,z):
    old=lessons(t);cut=state(t,TRAIN)
    n=len(z['ix']);p=z['p'].mean(0)
    items=menu(t);m=len(items)
    if not items:return dict(n=n,m=m)
    assert max(old['end'])<min(z['times'])
    initial,held=split(cut,old['end'])
    assert plan()[t][0]['end']<min(cut['times'][held])
    val={};price=np.array([r['expense']for r in items])
    memory=None
    for name,region in [(PRE,initial),(STAGE,held)]:
        info=rating(old,region)
        w=weights(p,old['prob'][region])
        local=worth(w,info,SCORE)
        global_=worth(np.ones((1,len(region))),info,SCORE)
        val[name]=np.sqrt(local*global_)
        if name==STAGE:
            memory=dict(change=old['change'][region],credit=info['credit'])
    val[MERGED]=np.sqrt(val[PRE]*val[STAGE])
    return dict(n=n,m=m,score=val[STAGE],both=val[MERGED],cost=price,
      weights=w,advice=info['advice'],old=memory,prob=p,first=vote(z['pred'],p.shape[-1]),
      words=lookup()[t],global_score=np.broadcast_to(global_,(n,m)),initial=val[PRE])


def plan_choice(d,method,version=PHRASING[1],test=STAGE,levels=BUDGET,forced=False,pay=None):
    n,m=d['n'],d['m'];ix=np.arange(n)
    out=dict(index=np.full(n,-1,int),pay=np.zeros(n,int),good=np.zeros(n,bool),
        query=np.full(n,-1,int),retrieval=np.zeros(n),proposals=np.zeros(n,int))
    if not m:return out
    reward=d['score']
    if test==MERGED:reward=d['both']
    if test==PRE:reward=d['initial']
    if test==REVIEW:reward=d['global_score']
    access=np.zeros((n,m));ref=np.full((n,m),-1,int)
    if method==AUTO:access[:]=1.
    else:
        for j,q in enumerate(d['words']):
            if method!=q['group']or q['status']!='search':continue
            if version!=PAIRED and q['version']!=version:continue
            want=d['first']==q['origin']
            out['proposals']+=want
            propensity=d['prob'][:,q['other']]
            for k,r in enumerate(q['found'][:levels]):
                pos=r['index']
                weight=want*propensity/(1.+k)
                good=weight>access[:,pos]
                access[good,pos]=weight[good]
                ref[good,pos]=j
    if pay is not None:
        assert method==AUTO
        access=np.where(d['cost'][None]==pay[:,None],access,0.)
    w=access*reward
    selected=np.argmax(w,axis=1)
    supported=w[ix,selected]>EPSILON
    do=supported.copy()
    if forced or pay is not None:
        do=access.max(1)>0.
        selected=np.where(supported,selected,np.argmax(access,1))
    out['index'][do]=selected[do]
    out['query'][do]=ref[ix,selected][do]
    out['retrieval'][do]=access[ix,selected][do]
    out['pay'][do]=d['cost'][selected[do]]
    out['good']=supported
    if pay is not None:np.testing.assert_equal(out['pay'],pay)
    return out


def methods():
    # Crossing two treatments here includes their effects on abstention. Not a per-word controlled effect.
    yield DEFAULT,LEARN,PHRASING[1],{}
    for m in (LEARN,CONTROL,BASIC,FALSE):
        for v in PHRASING:
            if m==LEARN and v==PHRASING[1]:continue
            yield m+'_'+v,m,v,{}
    for m in (PAIR,PREFIX,OTHER,AUTO):yield m,m,PHRASING[0],{}
    yield 'paid',AUTO,PHRASING[0],dict(equal=True)
    yield 'paid_pooled',AUTO,PHRASING[0],dict(equal=True,test=REVIEW)
    yield 'stable',LEARN,PHRASING[1],dict(test=MERGED)
    yield 'original',LEARN,PHRASING[1],dict(test=PRE)
    yield 'dual',LEARN,PAIRED,{}
    yield 'first',LEARN,PHRASING[1],dict(levels=1)
    yield 'force',LEARN,PHRASING[1],dict(force=True)
    yield 'commit',LEARN,PHRASING[1],dict(commit=True)
    yield 'every',LEARN,PHRASING[1],dict(force=True,commit=True)
    for key in (OLD,GAP,BLANK):yield key,LEARN,PHRASING[1],dict(kind=key)


def cfg(s):
    return dict(program=sha(Path(__file__)),data=[sha(k)for k in [PROOF,STUDY,PAYMENT,fitted(s),dossier(s),
                   snapshot(AUTOMATIC,s),snapshot(OLDER,s),snapshot(PRIOR_TRIAL,s)]],
           seed=SEED,seeds=list(SEEDS),controls=[list(x)for x in methods()],
           sources=[sha(Path(m.__file__))for m in (value_leadpolicy,value_leadindex,value_pagebid)])


def generate(t,s):
    tic=monotonic();arms={};record={}
    for level in PREDICTORS:
        z=reference(t,s,level)
        prefix=''if level==PRIMARY else level+'_'
        arms[level]=absent(z);d=scores(t,z);main=None
        arms[prefix+'earlier']=pick(result(PRIOR_TRIAL,t,s),prefix+'asked')
        for k,method,style,opts in methods():
            equal=opts.get('equal',False)
            act=plan_choice(d,method,style,opts.get('test',STAGE),opts.get('levels',BUDGET),
                    opts.get('force',False),main['pay']if equal else None)
            aligned='kind'in opts
            value,details=automatic_return(t,s,z,d,act,main['adopt']if aligned else None,
                 opts.get('commit',False),opts.get('kind',NEW),equal)
            if main is None:main=details
            if aligned:
                for name in ('query','index','pay','adopt'):np.testing.assert_equal(details[name],main[name])
            if k==BLANK:np.testing.assert_equal(z['p'],value['p'])
            arms[prefix+k]=value;record[prefix+k]=details
    q=BILL/s/(t+'.npz');note=q.with_suffix('.json')
    info={k:np.stack([r[k]for r in record.values()])for k in next(iter(record.values()))}
    meta=dict(terms=cfg(s),arms=list(record),sha=save_npz(q,**info))
    if note.is_file():assert read(note)==meta
    else:publish(note,meta)
    print(utc(),t,len(arms),round(monotonic()-tic,1),flush=True)
    return arms


def bill(t,s):
    p=BILL/s/(t+'.npz');q=read(p.with_suffix('.json'))
    assert q['terms']==cfg(s)and q['sha']==sha(p)
    with np.load(p,allow_pickle=False)as z:return q['arms'],dict(z)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    s=p.parse_args().stage
    freeze(TRIAL,s,cfg(s),generate,False)
    if s==CLOSE:review_calibration(TRIAL)
