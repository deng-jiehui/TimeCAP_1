"""Value each proposed question against two null decisions. No current hit, stance or density enters selection."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_data import CACHE
from value_sources import SESSION,save,hashkey
from urllib.parse import urlsplit
from zipfile import ZipFile
from contextlib import contextmanager
from fcntl import flock,LOCK_EX,LOCK_NB
from datetime import datetime,timezone
import csv,json,re,os,time,io
from value_public_tape import AREA,LOCAL,HOME,PART,SOURCES,archive,signature,stream
from value_tickbook import timeline,aligned,load as tape,OFFSET,RESOLUTION,LAG,MINUTE,PAUSE,file as tape_file
from value_teacherlog import feed as quotes
from zoneinfo import ZoneInfo
import value_public_tape,value_tickbook,sqlite3
from datetime import timedelta
from value_tapetime import (DAYS,MINIMUM,H,LENGTH,LAGGED,RESERVE,LOCAL_ZONE,REFERENCE,TAG,CLOCK,
    clock,minute,load_ as series)
from value_forumposts import (FINAL,DATABASE,SIGNED,QUALIFIED,DELAY,connection,reports as posts)
from value_partition import load as features,mark as aligned_stamp
import value_forumposts,value_tapetime
from value_screens import open_source,NOTE
import value_screens,pandas as pd
from value_barview import open_,date_,data_ as volumes
import value_barview
from value_snaptime import (verified,KEEP,ARCHIVE,ELAPSED,BUFFER,FAST)
from value_barview import TICKERS,MENU,DEST as PUBLISHED
import value_snaptime
from value_baskets import catalog,NOTEBOOK
from value_seek import write,w,REVISION,SYSTEM,LIMIT,request
from value_recipe import verify as decode
from value_streamtext import open_terms,scope,match,MARK as SOCIAL,tokenized,lexical
from value_speechbank import source as press,layout,channels,SIGN as RELEASES,BLOCK
from value_repoll import benchmark
import value_streamtext,value_speechbank,value_seek,value_baskets
from value_beats import (ROOT,FIND,ISSUE,DESK,CROWD,DIGITS,AGENDA,DIRECTIONS,REMARKS,book,
    hypotheses as proposals, label as initial)
import value_beats
from value_streamtext import verify as word_index
from value_partition import matrix,move,proportions
from value_backcast import delivery
from itertools import chain
from value_briefing import candidates,ticket,SPACE,language,good,frequent
from value_baskets import (CHANGE,PCTL,CATEGORIES,EXTRA,SUBSETS,SCREENS)
from value_barview import PHRASE
import value_briefing
from scipy.sparse import csr_matrix
from value_topicviews import (STORE,FIELDS,USUAL,VIEW,PLAIN,HEADER_ONLY,ALL,
      load as returns,mark as searched)
from value_assimilate import fit_step,shift
import value_topicviews
from scipy.special import softmax
from value_actionloss import (PHASES,TRAIN,CLOSE,EPSILON,UNIT,COHORT,setup,mark as payoff,training_log,apply,infer,evaluate)
from value_repoll import INCUMBENTS
import value_actionloss,value_repoll
from scipy.special import expit
from itertools import product

KERNEL=8.
ENOUGH=12
EQUALIZATION=1.e-3
DYNAMIC='conditional'
AUTO='pooled'
COLD='untrained'
FIRST='first'
SECOND='second'
RAW='literal'
WRITTEN='rewritten'
BETTER='selected'
GENERATOR=(RAW,WRITTEN,BETTER)
DIRECT='workshop'
OLDER='cold'
BOTH='all'
SHUFFLED='shifted'
DECISION='join'
PREMIUM=.0
POST='direction'
FREE='use'
EARNED='positive'
OVERLAP='matching'
SAME_DAY='sample'
SEPARATE='by_service'
PRIOR='routine'
SCALE=1.


def weights(a,b,local=True):
    # Prior-predictive overlap, computed before asking anything of the index.
    g=np.sqrt(np.maximum(0.,a))@np.sqrt(np.maximum(0.,b)).T
    w=np.exp(-KERNEL*np.maximum(0.,1.-g))if local else np.ones_like(g)
    return w/np.maximum(EPSILON,w.mean(axis=1,keepdims=True))


def value(brier,net,ok,w):
    # A gain must pay for its own unsuccessful attempts and must not come from hurting decisions.
    amount=w@brier
    size=np.sqrt(w@(brier**2)+EQUALIZATION)
    impact=w@net
    flips=np.sqrt(w@(net**2)+1.)
    reliable=(ok.sum(0)>=ENOUGH)[None]
    f=amount/(1.+size)
    factor=(1.+impact/flips)
    positive=(impact>=-EPSILON)&(amount>PREMIUM)&reliable
    return np.where(positive,f*factor,0.),f


def paired(arms,kind=BOTH):
    # An ablation on wording requires a well-formed sibling on the very same topic.
    chosen=defaultdict(dict)
    for row in arms:
        if row['method']=='automatic'or (kind!=BOTH and row['method']!=kind):continue
        chosen[row['item']][row['source']]=row
    entries=[];seen=set()
    for item,r in chosen.items():
        if ISSUE not in r or FIND not in r:continue
        a,b=r[ISSUE][PLAIN],r[FIND][PLAIN]
        signature=(a,b,r[ISSUE]['side'])
        if signature in seen:continue
        seen.add(signature)
        entries.append((a,b,r[ISSUE]['side'],item))
    return np.array(entries,dtype=int).reshape(-1,4)


def plans(hist,z):
    p=z['p'].mean(0);h=hist['memo']
    w=weights(p,h['prob'])
    uniform=weights(p,h['prob'],False)
    local,loc=value(h['brier'],h['net'],h['active'],w)
    fixed,glob=value(h['brier'],h['net'],h['active'],uniform)
    verdict=(fixed>0.)&(local>0.)
    mix=np.where(verdict,np.sqrt(fixed*local),0.)
    # Counterfactual attribution: shift the settled rewards as a group, preserve the query set.
    k=max(1,len(h['brier'])//2)
    target=np.roll(h['brier'],k,axis=0)
    wrong,_=value(target,np.roll(h['net'],k,axis=0),h['active'],w)
    return dict(p=p,w=w,pooled=fixed,conditional=mix,raw=loc,global_gain=glob,shifted=wrong,
             available=(h['hits'].mean(0) if h['hits'].size else np.empty(0)))


def choose_topics(meta,policy,pairs):
    x,y,classes,items=pairs.T
    p=meta['p'];n=len(p)
    if not len(x):return np.full(n,-1),np.full(n,-1),np.full(n,-1)
    plausibility=np.sqrt(np.maximum(0.,p[:,classes]*(1.-p[:,classes])))
    support=np.minimum(meta['available'][x],meta['available'][y])
    neutral=plausibility*(.25+support[None])
    if policy==COLD:ranking=neutral
    elif policy==FIRST:ranking=-np.broadcast_to(np.arange(len(x)),(n,len(x)))
    else:
        amounts=meta[policy]
        ranking=.5*(amounts[:,x]+amounts[:,y])
        if policy!=AUTO:ranking=ranking*plausibility
        worst=.5*(meta['raw'][:,x]+meta['raw'][:,y])
        if policy!=SHUFFLED:
            ranking=np.where(ranking>EPSILON,ranking,EPSILON*.1*np.tanh(worst))
    q=np.argmax(ranking,axis=1)
    return x[q],y[q],items[q]


def words(meta,rule,x,y,train=DYNAMIC):
    if rule==RAW:return x.copy()
    if rule==WRITTEN:return y.copy()
    assert rule==BETTER
    order=np.arange(len(x));r=meta[train]
    return np.where(r[order,y]>r[order,x]+EPSILON,y,x)


def fixed_task(hist,meta,agent=None,scope=None):
    # Pooled policy may take any generated query, including those lacking a paired rewrite.
    acts=sorted({a[PLAIN]for a in hist['cases']})
    n=len(meta['p']);out=np.full(n,-1)
    if not acts:return out
    prior=meta[AUTO][0];fallback=meta['global_gain'][0]
    keep=sorted(acts,key=lambda j:(-prior[j],-fallback[j],j))
    if scope!=SEPARATE:out[:]=keep[0];return out
    for i,a in enumerate(agent):
        if a<0:continue
        label=hist['keys'][a]['channel']
        out[i]=next(j for j in keep if hist['keys'][j]['channel']==label)
    return out


def schedule(hist,meta,policy=DYNAMIC,word=BETTER,propose=BOTH,forced=False,matched=None,
             scope=None,unit=False):
    n=len(meta['p']);steps=np.arange(n);identity=np.full(n,-1)
    if not hist['keys']:return identity.copy(),identity,np.zeros(n)
    if policy==AUTO and not unit:
        query=fixed_task(hist,meta,matched,scope)
    else:
        pairs=paired(hist['cases'],propose)
        x,y,identity=choose_topics(meta,policy,pairs)
        query=words(meta,word,x,y,SHUFFLED if policy==SHUFFLED else DYNAMIC)
    judge=policy if policy in (SHUFFLED,AUTO)else DYNAMIC
    confidence=meta[judge][steps,query]
    accepted=(confidence>EPSILON)
    if matched is not None:accepted=matched>=0
    if forced:accepted[:]=True
    return np.where(accepted,query,-1),identity,np.where(query>=0,confidence,0.)


def post_value(h,meta,index,chosen):
    # After observing the return, estimate how this direction worked before.
    n=len(index)
    if not h['keys']:return np.zeros(n)
    memo=h['memo'];old=memo['delta'][:,index,:].transpose(1,0,2)
    same=(old*chosen[:,None,:]).sum(-1)>EPSILON
    weight=meta['w']*same
    gain=(weight*memo['brier'][:,index].T).sum(1)
    net=(weight*memo['net'][:,index].T).sum(1)
    return np.where((same.sum(1)>=ENOUGH)&(net>=-EPSILON),gain,0.)


def historical_age(t,h,z):
    # A fixed-request, metadata-only reader retains the original match position and elapsed time.
    memo=h['memo'];_,_,prev=returns(t,TRAIN)
    def age(d):
        return np.where(d['hit'],np.log1p(d['span']),np.nan)
    x=age(prev)[memo['episodes']]
    v,_=infer(memo['pre'],memo['truth'],x,z['p'].mean(0),age(h['evidence']))
    return v


def act(z,h,meta,choices,post=POST,material='actual',scale=SCALE,anchor=None):
    a,topic,confidence=choices
    n=len(a);i=np.arange(n);asked=a>=0
    detail=dict(action=a,topic=topic,gain=confidence,cost=np.zeros(n,int),second=np.zeros(n),adopt=np.zeros(n,bool))
    if not np.any(asked):return absent(z),detail
    d=h['evidence']
    observed=asked&d['hit'][i,a];u=h['moves'][i,a]
    strength=post_value(h,meta,a,u)
    active=(strength>EPSILON)if post==POST else np.ones(n,bool)
    if anchor is not None:active=anchor
    change=observed&active
    if material=='prior':u=h['delayed'][i,a]
    if material=='time':u=h['age'][i,a]
    if material=='none':u=np.zeros_like(u)
    delta=np.where(change[:,None],u*scale,0.)
    out=delivery(z,a,asked,observed,delta)
    assert not np.any(out['step'][:,~change])
    fee=np.where(observed,d['bill'][i,a],0)
    detail.update(cost=fee,second=np.where(observed,strength,0.),adopt=change)
    return out,detail
