"""Censor unreachable queries before fetching. Compare against statistical and same-service alternatives."""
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

AGENT='smart'
MODEL='strict'
ENDOGENOUS='reach'
LIMITED='compact'
SCHEDULE='shared'
ORIGINAL='uncensored'
SUPPORT='action'
TIER='option'
LIQUID='empirical'
COSTING=(ENDOGENOUS,TIER,LIQUID)
TAGS=(DYNAMIC,AUTO,'pooled','numbers','free','confidence')
VERSIONS=(MODEL,PRIOR,'calendar')
BILLS=BOOKED.parent/'conditional'
NONE=-1


def plan(z,h,q):
    # The proposal table, clocks, possible ranges and historical returns, excluding current search results.
    memory={k:h[k]for k in ('memo','cases','keys')}
    meta=plans(memory,z)
    first,ids,gain=schedule(memory,meta)
    live=q['reachable']
    if live.shape[1]==0:
        x=np.zeros(len(first),bool)
        return memory,meta,first,x,x
    viable=sorted(set(r[PLAIN]for r in memory['cases']))
    possible=(first>=0)&live[np.arange(len(first)),first]
    common=live[:,viable].any(1)
    assert np.all(~possible|common)
    return memory,meta,first,possible,common


def codeword(q,metric):
    if metric==TIER:return q['benefit']
    if metric==LIQUID:return q['chance']
    if metric==ENDOGENOUS:return q['reachable'].astype(float)
    raise KeyError(metric)


def prospective(h,meta,q,kind,metric,required=None,service=None,mandatory=False):
    """A policy can use the learned return of its own question or any question, never the hidden answer."""
    n=len(meta['p']);idx=np.arange(n)
    none=np.full(n,NONE,dtype=int)
    if not h['keys']:return none,none,np.zeros(n)
    extra=codeword(q,metric)
    if kind=='phrase':
        x=paired(h['cases'])
        a,b,c,items=x.T
        quality=meta[DYNAMIC]
        marg=quality*extra
        side=np.sqrt(np.maximum(0.,meta['p'][:,c]*(1.-meta['p'][:,c])))
        ranking=(marg[:,a]+marg[:,b])*side
        win=ranking.argmax(1)
        l=a[win];r=b[win]
        take=np.where(marg[idx,r]>marg[idx,l]+EPSILON,r,l)
        item=items[win]
        ability=marg[idx,take]
    else:
        qid=np.array(sorted({r[PLAIN]for r in h['cases']}),int)
        if kind=='pooled':grade=meta[AUTO]
        elif kind=='numbers':grade=meta[DYNAMIC]
        elif kind=='free':grade=np.ones(extra.shape)
        elif kind=='confidence':grade=np.maximum(meta['raw'],0.)
        else:raise KeyError(kind)
        use=(grade*extra)[:,qid]
        if service is not None:
            groups=np.array([d['channel']for d in h['keys']])
            same=groups[service,None]==groups[qid][None]
            use=np.where(same,use,-np.inf)
        best=use.max(1)
        # For forced matched comparisons the fallback is a pooled, popularity-independent action.
        backup=meta[AUTO][:,qid]
        if service is not None:backup=np.where(same,backup,-np.inf)
        which=np.where(best>EPSILON,use.argmax(1),backup.argmax(1))
        take=qid[which];item=none
        ability=np.maximum(0.,best)
    ok=ability>EPSILON
    if required is not None:
        if mandatory:ok=required
        else:ok=ok&required
    return np.where(ok,take,-1),item,ability


def mask(choice,active):
    a,b,c=choice
    return np.where(active,a,-1),b,c


def proposals(z,h,q):
    tiny,meta,base,active,shared=plan(z,h,q)
    primary=schedule(tiny,meta)
    best=mask(primary,active)
    yield AGENT,best,{}
    yield 'no_refusal',best,dict(post=FREE)
    yield 'prior_time',best,dict(material='time')
    yield 'older',best,dict(material='prior')
    yield 'zero',best,dict(material='none')
    yield 'matched_global',schedule(tiny,meta,policy=AUTO,matched=best[0]),{}
    yield 'matched_service',schedule(tiny,meta,policy=AUTO,matched=best[0],scope=SEPARATE),{}
    yield 'mask_all',mask(primary,shared),{}
    for mode,trained in (('train',DYNAMIC),('plain',COLD)):
        for word,name in ((RAW,'topic'),(WRITTEN,'words'),(BETTER,'choice')):
            trial=schedule(tiny,meta,policy=trained,word=word,matched=best[0])
            yield mode+'_'+name,trial,{}
            joint=schedule(tiny,meta,policy=trained,word=word,matched=np.where(shared,0,-1))
            yield 'wide_'+mode+'_'+name,joint,{}
    for source in (OLDER,DIRECT):yield source,schedule(tiny,meta,propose=source,matched=best[0]),{}
    for label in ('phrase','numbers','pooled','free','confidence'):
        for rating in COSTING:
            if label in ('free','confidence')and rating!=TIER:continue
            choice=prospective(tiny,meta,q,label,rating)
            yield label+'_'+rating,choice,dict(post=FREE)if label=='free'else {}
            if label in ('numbers','pooled'):
                alt=prospective(tiny,meta,q,label,rating,active,best[0],True)
                yield 'exact_'+label+'_'+rating,alt,{}
    # Service is shared, but duration/number of documents may differ. No action can see a pool size first.
    yield 'time_unmatched',best,dict(material='time',post=FREE)
    yield 'paid_always',schedule(tiny,meta,forced=True),{}


def one(t,s,v):
    z=benchmark(t,s,v);h=apply(t,s,z);q=bound(t,s,v)
    h['age']=historical_age(t,h,z)
    meta=plans(h,z);outputs={};notes={}
    source=result(SOURCE,t,s)
    original=pick(source,ROLE if v==PRIOR else v+'_'+ROLE)
    for tag,selection,params in proposals(z,h,q):
        if v!=MODEL and tag not in (AGENT,'phrase_option','phrase_reach','numbers_reach','numbers_option','pooled_reach',
                                   'matched_service','prior_time','no_refusal','older'):continue
        if tag in ('prior_time','older','zero'):params['anchor']=notes[AGENT]['adopt']
        out,detail=act(z,h,meta,selection,**params)
        strict(z,out)
        if tag==AGENT:
            # This condition is guaranteed by the prequery calculation, then checked against all prior forecasts.
            np.testing.assert_array_equal(out['pred'],original['pred'])
            yes=out['asked']
            np.testing.assert_array_equal(out['p'][yes],original['p'][yes])
        if tag.startswith('exact_')or tag=='matched_service':
            np.testing.assert_array_equal(out['asked'],outputs[AGENT]['asked'])
            for i,j in zip(selection[0],notes[AGENT]['action']):
                if i>=0:assert h['keys'][i]['channel']==h['keys'][j]['channel']
        outputs[tag]=out;notes[tag]=detail
    return outputs,notes


def receipt(t,s,v,items,notes):
    f=BILLS/s/v/(t+'.json')
    q=f.with_suffix('.npz')
    spec=dict(clock=sha(SETUP),prior=v,stage=s,program=sha(Path(__file__)),task=t,first=sha(capseal(s,v)))
    if f.exists():
        assert read(f)['spec']==spec and read(f)['sha']==sha(q)
        return
    arrays={};rows=[]
    for k,item in items.items():
        l=notes[k]
        for b,w in l.items():arrays[k+'_'+b]=w
        ask=item['asked'][0];seen=item['observed'][0]
        change=(item['step']>0.).any(0)
        assert np.all(~change|seen)and np.all(~seen|ask)
        rows.append(dict(task=t,prior=v,method=k,opportunities=len(ask),
                  skipped=int((~ask).sum()),queries=int(ask.sum()),miss=int((ask&~seen).sum()),
                  retained=int((seen&~change).sum()),applied=int(change.sum()),units=int(l['cost'].sum())))
    if not q.exists():save_npz(q,**arrays)
    else:
        with np.load(q,allow_pickle=False)as old:
            for k,w in arrays.items():np.testing.assert_array_equal(w,old[k])
    publish(f,dict(spec=spec,sha=sha(q),rows=rows))
