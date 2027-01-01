"""Exact classification compression for a two-search policy with discrete first replies and a midrank follow-up."""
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
from value_purchases import (KERNEL,ENOUGH,EQUALIZATION,DYNAMIC,AUTO,COLD,FIRST,SECOND,RAW,WRITTEN,BETTER,
        DIRECT,OLDER,BOTH,SHUFFLED,POST,FREE,SEPARATE,PRIOR,plans,schedule,act,historical_age,paired)
import value_purchases
from value_purchasestudy import (TRIAL as SOURCE,DEST as BOOKED,ROLE,FEE,PHASES)
from value_backcast import moved
from value_actionloss import control,MAXIMUM
from value_skills import logits as prior_logits
import value_purchasestudy,value_backcast,value_skills
from value_reachability import seal as capseal,read_ as bound
from value_purchases import choose_topics,words,post_value
import value_reachability
from value_counsel import (AUTOMATIC,BASE,CELLS,METHOD,BASIS,QUEST,STYLE,posterior_,load_,charges,
    rewards,keep,opportunity,issued,extract,schedule as openings)
from value_purchases import ENOUGH
from value_gatesample import TRIAL as SKIPS
import value_counsel,value_qualifier,value_subtype,value_stipulate,value_gatesample

ROOT=BOOKED.parent/'compiled'
MAIN='strict'
FRONT='global_strict'
VERSION='strict'
GUARD=1.e-11
PREVIOUS='calendar'
RANK_TOL=1.e-8


def prior_plan(t,s):
    base=benchmark(t,s,PREVIOUS)
    first,act=openings(t,s,AUTOMATIC,VERSION,METHOD,STYLE,'free',BASIS,None,None)
    # Only the already fitted treatment price, never a reply, can select the first request.
    assert np.array_equal(act,first>=0)
    packets=[base['p']]
    if act.any():
        change=opportunity(t,s,AUTOMATIC,VERSION,METHOD)[1]
        record=rewards(t,s,AUTOMATIC,VERSION,METHOD)
        cls=load_(t,s)['c'][first]
        idx=np.arange(len(first))
        for k in range(CELLS):
            answer=np.full(change.shape[1:3],k,int)
            delta=extract(answer,change)
            allow=keep(record,answer,delta,QUEST)
            used=act&allow[idx,first]
            x=np.where(used,delta[:,idx,first],0.)
            packets.append(posterior_(base['p'],cls,x))
    return base,first,np.stack(packets)


def insertion_points(old):
    """One witness per distinct measurement, plus every non-empty interval between/toward the extremes."""
    values=np.unique(old[np.isfinite(old)])
    if not len(values):return np.empty(0)
    with np.errstate(over='ignore'):
        probes=np.r_[np.nextafter(values[0],-np.inf),values,np.nextafter(values,np.inf)]
    return np.unique(probes[np.isfinite(probes)])


def post(memo,j,w,delta):
    dot=delta@memo['delta'][:,j].T
    same=dot>EPSILON
    weighted=w[None]*same
    b=(weighted*memo['brier'][:,j]).sum(1)
    n=(weighted*memo['net'][:,j]).sum(1)
    actual=(same.sum(1)>=ENOUGH)&(n>=-EPSILON)&(b>EPSILON)
    # If a comparison is numerically borderline, keep the query instead of certifying its removal.
    near=(np.abs(dot-EPSILON)<GUARD).any(1)|((same.sum(1)>=ENOUGH)&
        ((np.abs(n+EPSILON)<GUARD)|(np.abs(b-EPSILON)<GUARD)))
    return actual,near


def response_map(h,z,w,i,j):
    """One column per live seed. Row zero is a rejection, missing article, malformed reply or unavailable number."""
    old=z['pred'][:,i]
    if j<0:return old[None],False
    x=h['readings'][:,j]
    grid=insertion_points(x)
    if not len(grid):return old[None],False
    p=z['p'][:,i]
    prob=np.broadcast_to(p.mean(0),(len(grid),p.shape[1]))
    delta,_=infer(h['pre'],h['truth'],x[:,None],prob,grid[:,None])
    change=delta[:,0]
    allow,near=post(h,j,w,change)
    act=np.where(allow[:,None],change,0.)
    action=moved(p[None],act[:,None,:])
    scores=z['off'][None,:,i,:]+z['slope'][None,:,i,:]*action
    choice=scores.argmax(-1)
    border=np.diff(np.sort(scores,axis=-1)[...,-2:],axis=-1)
    ambiguous=bool(near.any()or ((border[...,0]<RANK_TOL)&allow[:,None]).any())
    return np.vstack((old,choice)),ambiguous


def simplify(letters,keys,weak):
    """Omit a parent iff all branches are equivalent as functions of the same remaining query."""
    changes=np.array([bool(np.any(a!=a[0]))for a in letters])|np.asarray(weak)
    if any(weak):return True,changes
    same_no_answer=all(np.array_equal(a[0],letters[0][0])for a in letters)
    if not same_no_answer:return True,changes
    if not changes.any():return False,changes
    if not changes.all()or len(set(keys))>1:return True,changes
    same=all(np.array_equal(a,letters[0])for a in letters[1:])
    return not same,changes


def compile_(t,s):
    base,first,probs=prior_plan(t,s)
    h=training_log(t);cases,keys,_=returns(t,TRAIN)
    memory=dict(cases=cases,keys=keys,memo=h)
    states=[];allocations=[];weights=[]
    for p in probs:
        a=base|dict(p=p,pred=posterior(base,p))
        meta=plans(memory,a)
        request=schedule(memory,meta)[0]
        states.append(a);allocations.append(request)
        weights.append(meta['w'])
    query=np.stack(allocations)
    hard=np.stack([a['pred']for a in states])
    base_needs=(first>=0)&np.any(hard!=hard[0],axis=(0,1))
    root=np.zeros(len(first),bool);second=np.zeros(query.shape,bool);doubt=second.copy()
    probes=np.zeros(query.shape,np.int32)
    for i,u in enumerate(first):
        letters=[];cache={}
        for b,z in enumerate(states):
            j=int(query[b,i])
            code=(j,z['p'][:,i].tobytes())
            if code not in cache:
                cache[code]=response_map(h,z,weights[b][i],i,j)
            matrix,undecided=cache[code]
            letters.append(matrix)
            doubt[b,i]=undecided
            probes[b,i]=len(matrix)
        need,change=simplify(letters,query[:,i],doubt[:,i])
        root[i]=u>=0 and need
        second[:,i]=(query[:,i]>=0)&change
    assert np.all(~base_needs|root)
    return dict(ids=base['ids'],probs=probs,forecast=hard,request=first,queries=query,base_needs=base_needs,
            root=root,second=second,unstable=doubt,representatives=probes)


def policy(s):return ROOT/'rules'/s/'complete.json'


def cfg(s):
    return dict(stage=s,source=sha(Path(__file__)),memo=sha(payoff()),trajectory=sha(records(s)),
        profiles=sha(value_subtype.mark(s)),contracts=sha(searched(TRAIN)),
        method=FRONT,initial=BASIS,precision=GUARD,margin=RANK_TOL,main=MAIN,seed=SEED,seeds=list(SEEDS),
        modules=[sha(Path(m.__file__))for m in (value_counsel,value_subtype,value_qualifier,value_backcast,
                     value_actionloss,value_purchases,value_repoll,value_assimilate,value_skills)])


def run(s):
    start=monotonic();dest=policy(s);spec=cfg(s)
    if dest.exists():
        for t in TASKS:load_plan(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        note=dest.parent/(t+'.json');pack=note.with_suffix('.npz')
        if not note.exists():
            tic=monotonic()
            a=compile_(t,s)
            if not pack.exists():save_npz(pack,**a)
            else:
                with np.load(pack,allow_pickle=False)as d:
                    for k,v in a.items():np.testing.assert_array_equal(d[k],v)
            info=dict(former=int((a['request']>=0).sum()),prior_only=int(a['base_needs'].sum()),
                     first=int(a['root'].sum()),unresolved=int(a['unstable'].sum()),
                     possible_replies=int(a['representatives'].sum()),opportunity=int(a['second'].any(0).sum()))
            publish(note,dict(spec=spec,file=sha(pack),info=info,utc=utc(),seconds=monotonic()-tic))
        record=read(note)
        assert record['spec']==spec and record['file']==sha(pack)
        print(utc(),t,record['info'],flush=True)
        files[t]=sha(note)
    publish(dest,dict(spec=spec,files=files,utc=utc(),seconds=monotonic()-start))


@lru_cache(14)
def load_plan(t,s):
    dest=policy(s);spec=cfg(s)
    m=read(dest);g=dest.parent/(t+'.json');p=g.with_suffix('.npz')
    r=read(g)
    assert r['spec']==spec==m['spec'] and r['file']==sha(p)and sha(g)==m['files'][t]
    with np.load(p,allow_pickle=False)as f:d=dict(f)
    np.testing.assert_array_equal(d['ids'],state(t,s)['ids'])
    return d


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('s',choices=PHASES)
    run(p.parse_args().s)
