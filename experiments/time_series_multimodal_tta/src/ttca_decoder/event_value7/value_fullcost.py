"""From fixed routine inputs to the final query. Do not mistake incremental calls for end-to-end costs."""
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
from value_flowbook import OUTCOME,material,replay,BEFORE,COMPLETE,CONTROL,JET
from value_follow import TRIAL as FOLLOW,TARGET as LOGBOOK
from value_ledgerday import TRIAL as DAYS,AUTO as SUBSCRIBE
import value_follow,value_ledgerday

DESTINATION=COMPILED/'end_to_end'
MEASURES=(CONTROL,BEFORE,'two_full','interval',JET,COMPLETE)
COLUMNS=('first','second','dates','third','fourth')
KEYS=('first_doc','recheck','calendar','third_fields','announcements','messages','transactions')
SUBSCRIPTION='complete'


def clock(t,s):
    z=state(t,s);a=result(FOLLOW,t,s);b=result(DAYS,t,s)
    first=pick(a,'first');second=pick(a,SUBSCRIPTION);subscription=pick(b,SUBSCRIBE)
    c=benchmark(t,s,PREVIOUS)
    np.testing.assert_array_equal(c['p'],subscription['p'])
    np.testing.assert_array_equal(pick(b,'complete')['p'],second['p'])
    np.testing.assert_array_equal(pick(a,PRIOR)['p'],z['p'])
    np.testing.assert_array_equal(z['ids'],b['ids'])
    np.testing.assert_array_equal(z['ids'],a['ids'])
    paid=(first['request'][0]>=0)
    subscribed=subscription['request'][0]>=0
    check=np.zeros(len(paid),bool);hit=check.copy()
    file=LOGBOOK/s/(t+'.json')
    r=read(file)
    assert r['code']==sha(Path(value_follow.__file__))and r['source']==sha(snapshot(value_follow.PARENT,s))
    bill=r['decisions'][SUBSCRIPTION]
    for row in bill['steps']:
        i=row['i'];assert row['id']==str(z['ids'][i])
        if row['bill']:
            assert paid[i]and not check[i]and row['sent']
            check[i]=True
            hit[i]=row['receipt']>=0
    assert check.sum()==bill['summary']['billed']and (check&~hit).sum()==bill['summary']['blank']
    assert np.all(~check|paid)
    return dict(first=paid,second=check,dates=subscribed,first_doc=first['observed'][0],recheck=hit,
                calendar=subscription['observed'][0])


def combine(t,s,mode,initial):
    info=OUTCOME/s/(t+'.json');q=info.with_suffix('.npz')
    assert read(info)['sha']==sha(q)
    ref=mode if mode!='interval'else CONTROL
    with np.load(q,allow_pickle=False)as d:
        row=lambda k:d[ref+'_'+k]
        third=row('first')>=0
        fees=row('first_fee')
        if mode!='interval':
            last=row('second')>=0
            costs={k:row(v)for k,v in zip(KEYS[-3:],(DESK,CROWD,DIGITS))}
    if mode=='interval':
        f=PREPLANS/s/MAIN/(t+'.json')
        assert read(f)['sha']==sha(f.with_suffix('.npz'))
        with np.load(f.with_suffix('.npz'),allow_pickle=False)as book:
            actions=book[ACTOR+'_action']
            last=actions>=0;expense=book[ACTOR+'_cost']
        keys=returns(t,s)[1]
        costs={k:np.array([expense[i]if j>=0 and keys[j]['channel']==c else 0 for i,j in enumerate(actions)])
               for c,k in zip((DESK,CROWD,DIGITS),KEYS[-3:])}
    return initial|dict(third=third,fourth=last,third_fields=fees,**costs)


def count(rows):
    lengths={len(row)for row in rows.values()};assert len(lengths)==1
    n=next(iter(lengths))
    bill=np.stack([rows[k]for k in COLUMNS]).astype(int)
    assert set(np.unique(bill))<={0,1}
    uses=bill.sum(0);calls=int(uses.sum())
    support=int(np.sum(uses>0))
    inventory={k:int(values.sum())for k,values in rows.items()}
    return dict(n=n,**inventory,calls=calls,no_lookup=n-support,covered=support,
             extra=int((bill[-2:]).sum()),common=int((bill[:3]).sum()))


def setup_(s):
    return dict(code=sha(Path(__file__)),stage=s,baseline=sha(records(s)),follow=sha(snapshot(FOLLOW,s)),
        review=sha(LOGBOOK/s/'totals.json'),entries={t:sha(LOGBOOK/s/(t+'.json'))for t in TASKS},
        calendar=sha(snapshot(DAYS,s)),flow=sha(OUTCOME/s/'complete.json'),additional=sha(PREPLANS/s/'complete.json'),
        seed=SEED,seeds=list(SEEDS),rules=list(MEASURES),source=sha(Path(value_flowbook.__file__)))


def run(s):
    tic=monotonic();f=DESTINATION/s/'complete.json';q=f.with_suffix('.csv');path=f.with_suffix('.npz')
    cfg=setup_(s)
    if f.exists():
        done=read(f)
        assert done['spec']==cfg and done['table']==sha(q)and done['detail']==sha(path)
        return
    items={};rows=[];total=defaultdict(Counter)
    for t in TASKS:
        z=state(t,s);base=clock(t,s)
        items[t+'_ids']=z['ids']
        for kind in MEASURES:
            entry=combine(t,s,kind,base)
            for name,u in entry.items():items[t+'_'+kind+'_'+name]=u
            stat=count(entry);total[kind].update(stat)
            rows.append(dict(task=t,method=kind,**stat))
    for k,r in total.items():
        rows.append(dict(task='all',method=k,**r))
        assert r['common']==read(LOGBOOK/s/'totals.json')['rollup'][SUBSCRIPTION]['total']+r['dates']
        print(k,*[name+'='+str(r[name])for name in (*COLUMNS,'calls','no_lookup','covered')])
    if not path.exists():save_npz(path,**items)
    else:
        with np.load(path,allow_pickle=False)as d:
            for k,v in items.items():np.testing.assert_array_equal(v,d[k])
    publish(f,dict(spec=cfg,table=table(q,rows),detail=sha(path),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
