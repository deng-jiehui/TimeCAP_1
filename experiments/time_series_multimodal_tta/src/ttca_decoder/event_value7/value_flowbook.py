"""Ablate and count both logical requests separately. Reuse every existing action's saved response."""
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
from value_decisiontree import (ROOT as COMPILED,MAIN,FRONT,VERSION,PREVIOUS,policy,load_plan,simplify,
          prior_plan,insertion_points,response_map)
import value_decisiontree

OUTCOME=COMPILED/'executed'
TRIAL='flowbook'
BEFORE='certified_auto'
COMPLETE='certified_agent'
CONTROL='strict'
MASK='calendar'
JET='sparse_second'


def material(t,s):
    # Prior policy can be inspected before release; response decoding starts only after taking it.
    a=load_plan(t,s)
    v=benchmark(t,s,PREVIOUS)
    raw=result(value_stipulate.TRIAL,t,s)
    front=pick(raw,FRONT)
    j=a['request'];n=len(j)
    slots=np.arange(n)
    np.testing.assert_array_equal(front['request'][0],j)
    letters=np.zeros(n,int)
    if np.any(j>=0):
        reply=issued(t,s,AUTOMATIC,VERSION)
        letters=np.where(j>=0,reply[slots,j]+1,0).astype(int)
    assert np.all((letters>=0)&(letters<a['forecast'].shape[0]))
    # Exact replay under the earlier uncensored policy, without calling the language model.
    expected=a['probs'].transpose(0,2,1,3)[letters,slots].transpose(1,0,2)
    np.testing.assert_array_equal(expected,front['p'])
    originals=result(SOURCE,t,s)
    full=pick(originals,'strict_agent')
    empty=pick(originals,'calendar_agent')
    np.testing.assert_array_equal(full['request'][0],a['queries'][letters,slots])
    np.testing.assert_array_equal(empty['request'][0],a['queries'][0])
    return a,v,front,letters,full,empty


def reconstruct(v,p,request,observed):
    def dup(x):return np.broadcast_to(x,v['pred'].shape).copy()
    out=dict(p=p,pred=posterior(v,p),request=dup(request),asked=dup(request>=0),observed=dup(observed),
             step=np.max(np.abs(p-v['p']),axis=-1))
    strict(v,out)
    return out


def replay(t,s,kind,raw):
    a,v,front,letters,full,empty=raw
    j=a['request'];n=len(j);rows=np.arange(n)
    if kind==BEFORE:root=a['base_needs']
    elif kind==COMPLETE:root=a['root']
    else:root=j>=0
    code=np.where(root,letters,0)
    first=np.where(root,j,-1)
    base=np.where(root[None,:,None],front['p'],v['p'])
    received=root&front['observed'][0]
    if kind in (CONTROL,BEFORE):
        secondary=np.zeros(n,bool)
    elif kind=='two_full':
        secondary=a['queries'][code,rows]>=0
    elif kind in (COMPLETE,JET):
        secondary=a['second'][code,rows]
    else:raise ValueError(kind)
    next_=np.where(secondary,a['queries'][code,rows],-1)
    assert np.all(~secondary|(next_>=0))
    follow=np.where(root[None,:,None],full['p'],empty['p'])
    hit=secondary&np.where(root,full['observed'][0],empty['observed'][0])
    p=np.where(secondary[None,:,None],follow,base)
    # Main file gives a union-of-request flag. The audit table has the disaggregated bills and ids.
    request=np.where(root,j,next_)
    item=reconstruct(v,p,request,received|hit)
    target=front if kind in (CONTROL,BEFORE)else full
    np.testing.assert_array_equal(target['pred'],item['pred'])
    assert np.all(root<=front['asked'][0])
    fee=np.zeros(n,int)
    if root.any():fee[root]=charges(t)[j[root]]
    arm,keys,d=returns(t,s)
    columns={c:np.zeros(n,int)for c in (DESK,CROWD,DIGITS)}
    for i in np.flatnonzero(secondary):
        k=next_[i]
        assert bool(d['hit'][i,k])==bool(hit[i])
        columns[keys[k]['channel']][i]=d['bill'][i,k]
    second_effect=secondary&np.any(p!=base,axis=(0,2))
    assert not np.any(second_effect&~hit)
    detail=dict(first=first,first_hit=received,first_fee=fee,reply=code,second=next_,second_hit=hit,
            spent=root.astype(int)+secondary.astype(int),second_applied=second_effect,
            initial_change=np.any(v['p']!=base,axis=(0,2)),**columns)
    return item,detail


def calculate(t,s):
    raw=material(t,s)
    z=raw[1]
    out={k:absent(benchmark(t,s,k))for k in (PRIOR,PREVIOUS)}
    rows=[];data_={}
    for kind in (CONTROL,BEFORE,'two_full',JET,COMPLETE):
        out[kind],notes=replay(t,s,kind,raw)
        spent=notes['spent']
        row=dict(task=t,method=kind,n=len(spent),first=int((notes['first']>=0).sum()),
            first_valid=int(notes['first_hit'].sum()),first_units=int(notes['first_fee'].sum()),
            second=int((notes['second']>=0).sum()),second_valid=int(notes['second_hit'].sum()),
            second_used=int(notes['second_applied'].sum()),book=int(notes[DESK].sum()),
            comments=int(notes[CROWD].sum()),market=int(notes[DIGITS].sum()),
            total=int(spent.sum()),skipped=int((spent==0).sum()),both=int((spent==2).sum()))
        rows.append(row)
        data_.update({kind+'_'+k:x for k,x in notes.items()})
    f=OUTCOME/s/(t+'.json');q=f.with_suffix('.npz')
    if not q.exists():save_npz(q,**data_)
    else:
        with np.load(q,allow_pickle=False)as d:
            for k,x in data_.items():np.testing.assert_array_equal(x,d[k])
    expected=dict(rows=rows,sha=sha(q),code=sha(Path(__file__)),plan=sha(policy(s)))
    if f.exists():assert read(f)==expected
    else:publish(f,expected)
    return out


def setup_(s):
    return dict(seed=SEED,seeds=list(SEEDS),stage=s,prior=sha(snapshot(value_stipulate.TRIAL,s)),
           plan=sha(policy(s)),earlier=sha(snapshot(SOURCE,s)),reader=sha(searched(s)),
           code=sha(Path(__file__)),source=sha(Path(value_decisiontree.__file__)),armed=COMPLETE)


def run(s):
    freeze(TRIAL,s,setup_(s),calculate,False)
    f=OUTCOME/s/'complete.json';csv=f.with_suffix('.csv')
    rows=[];files={}
    for t in TASKS:
        note=f.parent/(t+'.json')
        r=read(note)
        assert r['sha']==sha(note.with_suffix('.npz'))
        files[t]=sha(note);rows.extend(r['rows'])
    if f.exists():
        assert read(f)==dict(files=files,source=sha(snapshot(TRIAL,s)),summary=sha(csv))
    else:
        publish(f,dict(files=files,source=sha(snapshot(TRIAL,s)),summary=table(csv,rows)))
    for kind in (CONTROL,BEFORE,'two_full',JET,COMPLETE):
        part=[r for r in rows if r['method']==kind]
        print(kind,' '.join(k+'='+str(sum(r[k]for r in part))for k in part[0]if k not in ('task','method')))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
