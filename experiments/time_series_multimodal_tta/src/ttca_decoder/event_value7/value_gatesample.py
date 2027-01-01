"""Locked comparisons of pre-search reachability, phrasing and learned utility."""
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
from value_paidgate import AGENT,MODEL,VERSIONS,BILLS,one,receipt
import value_paidgate

TRIAL='gatesample'
VIEWS=('routine','strict','calendar','global')


def setup_(s):
    return dict(stage=s,code=sha(Path(__file__)),phases=list(VERSIONS),reference=sha(snapshot(SOURCE,s)),
                logs=sha(payoff()),caps=[sha(capseal(s,v))for v in VERSIONS],seed=SEED,seeds=list(SEEDS),
                method=AGENT,base=MODEL,frozen=[sha(Path(x.__file__))for x in
                 (value_paidgate,value_reachability,value_purchases,value_actionloss,value_topicviews)])


def suite(t,s):
    out={v:absent(benchmark(t,s,v))for v in VIEWS}
    out['uncensored']=pick(result(SOURCE,t,s),'strict_agent')
    for v in VERSIONS:
        items,notes=one(t,s,v)
        receipt(t,s,v,items,notes)
        prefix=''if v==MODEL else v+'_'
        for k,item in items.items():out[prefix+k]=item
    return out


def seal(s):
    a=BILLS/s/'complete.json'
    keys={};rows=[];p=a.with_suffix('.csv')
    for v in VERSIONS:
        for t in TASKS:
            path=BILLS/s/v/(t+'.json')
            d=read(path)
            assert d['sha']==sha(path.with_suffix('.npz'))
            rows.extend(d['rows'])
            keys[v+'/'+t]=sha(path)
    if not a.exists():publish(a,dict(keys=keys,source=sha(snapshot(TRIAL,s)),file=table(p,rows)))
    else:assert read(a)==dict(keys=keys,source=sha(snapshot(TRIAL,s)),file=sha(p))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    s=p.parse_args().stage
    freeze(TRIAL,s,setup_(s),suite,False)
    seal(s)
    if s==CLOSE:review_calibration(TRIAL)
