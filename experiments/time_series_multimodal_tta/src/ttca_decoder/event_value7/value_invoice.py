"""Control for service and actual records consumed. Common caps use both responses; diagnostic, never deployed."""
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
from value_flowbook import TRIAL as BILLING
from value_topicviews import zeros,panel
from value_purchases import fixed_task
from value_paidgate import MODEL as ANCHOR,AGENT as ACTOR,BILLS as PREPLANS
import value_flowbook,value_paidgate

ROOTPAY=COMPILED.parent/'matched'
FACTOR=('plain_subject','plain_language','taught_subject','taught_language')
STRONG=('actor','statistical')
SERVICE=('actor','same_service')
DRAFT=('taught_subject','taught_language','actor')
COMPETE=('actor','plain_choice')
TESTS={'factor':FACTOR,'direct':STRONG,'season':SERVICE,'word':DRAFT,'choice':COMPETE}
METHODS=tuple(dict.fromkeys(chain.from_iterable(TESTS.values())))
TRIAL='invoice'
STUDY='gatesample'
TERMINALS=('matched_service','exact_numbers_reach')


def top_in_scope(h,meta,service):
    # Same source family, opportunities, historical availability and outcome prior, but no training reward for topic ranking.
    cases=paired(h['cases'])
    for day,sid in enumerate(service):
        if sid<0:continue
        source=h['keys'][sid]['channel']
        keep=np.array([h['keys'][row[0]]['channel']==source for row in cases])
        a,b,side,items=cases[keep].T
        assert len(a)>0
        assert all(h['keys'][j]['channel']==source for j in b)
        p=meta['p'][day,side]
        support=np.minimum(meta['available'][a],meta['available'][b])
        ranking=np.sqrt(p*(1.-p))*(.25+support)
        u=int(ranking.argmax())
        yield day,a[u],b[u]


def allocations(t,s,h,meta):
    q=result(STUDY,t,s)
    take=lambda name:pick(q,name)['request'][0]
    first=take(ACTOR)
    a=np.full_like(first,-1);b=a.copy()
    for i,u,v in top_in_scope(h,meta,first):
        a[i]=u;b[i]=v
    row=np.arange(len(first))
    decided=np.where(meta[DYNAMIC][row,b]>meta[DYNAMIC][row,a]+EPSILON,b,a)if len(h['keys'])else a.copy()
    options=dict(plain_subject=a,plain_language=b,plain_choice=decided,taught_subject=take('train_topic'),
                taught_language=take('train_words'),actor=first,
                same_service=take(TERMINALS[0]),statistical=take(TERMINALS[1]))
    for group in options.values():
        np.testing.assert_array_equal(group>=0,first>=0)
        assert all(h['keys'][j]['channel']==h['keys'][k]['channel']for j,k in zip(first,group)if j>=0)
    return options


def matched(ledger,members):
    return np.minimum.reduce([ledger[a]for a in members])


def billed(h,orders):
    raw=h['evidence']['bill']
    d={}
    for kind,chosen in orders.items():
        fee=np.zeros(len(chosen),int)
        yes=np.flatnonzero(chosen>=0)
        fee[yes]=raw[yes,chosen[yes]]
        d[kind]=fee
    return d


def subset_(t,s,z,h,clock,orders,ledger):
    # The database only needs to retrieve truncated prefixes for this new, counterfactual comparison.
    views={};needed=set()
    for k,group in TESTS.items():
        spend=matched(ledger,group)
        for name in group:
            short=(spend>0)&(spend<ledger[name])
            for i in np.flatnonzero(short):
                needed.add((int(i),int(orders[name][i]),int(spend[i])))
    if not needed:return views
    idx=h['evidence']
    with open_terms()as (c,q):
        for i,j,m in sorted(needed):
            action=h['keys'][j]
            assert action['channel']==CROWD and idx['hit'][i,j]
            items=tuple(action['words'])
            cut=int(clock[i])
            words=None if items==ALL else ' '.join(items)
            ids=match(c,q,cut,words,cap=m)
            assert len(ids)==m and ids[0]==idx['latest'][i,j] and ids[-1]>idx['id'][i,j]
            x=panel(q['at'][ids],q['vote'][ids],cut)[2]
            views[i,j,m]=float(x)
    return views


def restricted(z,h,meta,choice,cost,amount,views):
    live=choice>=0
    action=choice,-np.ones(len(choice),int),np.zeros(len(choice))
    assert np.all(amount<=cost) and not np.any(amount[~live])
    if not live.any():return absent(z)
    d=h['evidence']
    # Selected action receives exactly the same number of artifacts as its comparison.
    # A unilateral non-hit forces both to retain their prior, including the denominator of the comparison.
    active=np.flatnonzero(live);indices=(active,choice[active])
    assert np.all(d['bill'][indices]==cost[active])
    presence=d['hit'].copy();actual=d['bill'].copy()
    presence[indices]=amount[active]>0;actual[indices]=amount[active]
    moves=h['moves'].copy();skipped=np.flatnonzero(live&(amount==0))
    moves[skipped,choice[skipped],:]=0.
    use=np.flatnonzero((amount>0)&(amount<cost))
    if len(use):
        x=h['x'][use].copy()
        for r,i in enumerate(use):
            j=int(choice[i])
            x[r,j]=views[int(i),j,int(amount[i])]
        memo=h['memo']
        shocks,eligible=infer(memo['pre'],memo['truth'],memo['readings'],z['p'].mean(0)[use],x)
        moves[use,choice[use]]=shocks[np.arange(len(use)),choice[use]]
    counterfactual=h|dict(evidence=d|dict(hit=presence,bill=actual),moves=moves)
    item,detail=act(z,counterfactual,meta,action)
    np.testing.assert_array_equal(detail['cost'],amount)
    return item


def service_count(h,choices,count):
    r=defaultdict(int)
    for i in np.flatnonzero(choices>=0):r[h['keys'][choices[i]]['channel']]+=int(count[i])
    return dict(articles=r[DESK],opinions=r[CROWD],bars=r[DIGITS])


def suite(t,s):
    z=benchmark(t,s,ANCHOR)
    h=apply(t,s,z);meta=plans(h,z)
    orders=allocations(t,s,h,meta)
    ledger=billed(h,orders)
    views=subset_(t,s,z,h,z['times'],orders,ledger)
    f=ROOTPAY/s/(t+'.json');path=f.with_suffix('.npz')
    d={};rows=[]
    result_={k:absent(benchmark(t,s,k))for k in (PRIOR,ANCHOR)}
    for prefix,group in [('open',METHODS),*TESTS.items()]:
        total=matched(ledger,group)
        for arm in group:
            cost=ledger[arm];fee=cost if prefix=='open'else total
            query=orders[arm]
            method=prefix+'_'+arm
            result_[method]=restricted(z,h,meta,query,cost,fee,views)
            if prefix=='open'and arm in ('actor','statistical','same_service'):
                old={x:y for x,y in zip(('actor','statistical','same_service'),(ACTOR,TERMINALS[1],TERMINALS[0]))}
                ref=pick(result(STUDY,t,s),old[arm])
                np.testing.assert_array_equal(result_[method]['p'],ref['p'])
            rows.append(dict(task=t,method=method,n=len(query),paid=int((query>=0).sum()),
                       used=int((fee>0).sum()),ordinary_miss=int(((query>=0)&(cost==0)).sum()),
                       held=int(((cost>0)&(fee==0)).sum()),truncated=int(((fee>0)&(fee<cost)).sum()),
                       **service_count(h,query,fee)))
            d[method+'_choice']=query
            d[method+'_used']=fee
    if not path.exists():save_npz(path,**d)
    else:
        with np.load(path,allow_pickle=False)as a:
            for k,x in d.items():np.testing.assert_array_equal(x,a[k])
    spec=dict(code=sha(Path(__file__)),result=sha(path),info=rows)
    if f.is_file():assert read(f)==spec
    else:publish(f,spec)
    return result_


def cfg(s):
    return dict(code=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),counterfactual=True,
         prior=sha(snapshot(STUDY,s)),older=sha(payoff()),articles=sha(searched(s)),
         tests={k:list(v)for k,v in TESTS.items()},compiled=sha(PREPLANS.joinpath(s,'complete.json')),
         modules=[sha(Path(x.__file__))for x in (value_topicviews,value_actionloss,value_purchases,value_streamtext)])


def bill(s):
    f=ROOTPAY/s/'complete.json';q=f.with_suffix('.csv')
    hashes={};rows=[]
    for t in TASKS:
        h=f.parent/(t+'.json');a=read(h)
        assert a['result']==sha(h.with_suffix('.npz'))
        hashes[t]=sha(h);rows.extend(a['info'])
    if f.exists():assert read(f)==dict(files=hashes,table=sha(q),source=sha(snapshot(TRIAL,s)))
    else:publish(f,dict(files=hashes,table=table(q,rows),source=sha(snapshot(TRIAL,s))))
    for k,m in TESTS.items():
        for item in m:
            group=[r for r in rows if r['method']==k+'_'+item]
            print(k,item,*(sum(r[x] for r in group)for x in ('paid','used','articles','opinions','bars','held','truncated')))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    s=p.parse_args().stage
    freeze(TRIAL,s,cfg(s),suite,False)
    bill(s)
    if s==CLOSE:review_calibration(TRIAL)
