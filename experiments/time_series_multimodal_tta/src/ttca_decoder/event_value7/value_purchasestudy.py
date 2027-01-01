"""Pay once. Compare raw and rewritten terms on the same topic, dates and model, plus an automatic reader."""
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

TRIAL='purchasestudy'
DEST=SPACE/'acceptance'
ON_TOP=('strict','calendar')
TERMS=('subject','words')
ROLE='agent'
FEE='auto_service'
AUDIT=(ROLE,'raw','rewritten','literal_control','writer_control',FEE,'auto_full','time','reuse',
       'commit','always','joint','permuted','old','workshop','no_search')
VOICES=('routine','strict','calendar','global')


def proposals_(h,meta):
    generate=lambda **kw:schedule(h,meta,**kw)
    main=generate();same=main[0]
    yield ROLE,main,{}
    yield 'raw',generate(word=RAW,matched=same),{}
    yield 'rewritten',generate(word=WRITTEN,matched=same),{}
    yield 'literal_control',generate(policy=COLD,word=RAW,matched=same),{}
    yield 'writer_control',generate(policy=COLD,word=WRITTEN,matched=same),{}
    yield 'unlearned',generate(policy=COLD,matched=same),{}
    yield FEE,generate(policy=AUTO,matched=same,scope=SEPARATE),{}
    yield 'auto_dates',generate(policy=AUTO,matched=same),{}
    yield 'auto_full',generate(policy=AUTO),{}
    yield 'auto_must',generate(policy=AUTO,forced=True),dict(post=FREE)
    yield 'time',main,dict(material='time')
    yield 'reuse',main,dict(material='prior')
    yield 'no_search',main,dict(material='none')
    yield 'commit',main,dict(post=FREE)
    yield 'always',generate(forced=True),{}
    yield 'joint',generate(forced=True),dict(post=FREE)
    yield 'permuted',generate(policy=SHUFFLED),{}
    yield 'old',generate(propose=OLDER),{}
    yield 'workshop',generate(propose=DIRECT),{}
    yield 'word_free',generate(word=RAW),{}
    yield 'all_written',generate(word=WRITTEN),{}
    yield 'both_written',generate(word=WRITTEN,forced=True),dict(post=FREE)
    yield 'both_literal',generate(word=RAW,forced=True),dict(post=FREE)


def check_controls(iterable,h):
    positions={};cases=paired(h['cases'])
    for k,(a,b,c),kw in iterable:
        positions[k]=(a,b)
    main,identity=positions[ROLE]
    for k in ('raw','rewritten','literal_control','writer_control','unlearned',FEE,'auto_dates'):
        other,topic=positions[k]
        np.testing.assert_array_equal(main>=0,other>=0)
        if k in ('raw','rewritten'):np.testing.assert_array_equal(topic,identity)
        if k==FEE:
            for m,n in zip(main,other):
                if m>=0:assert h['keys'][m]['channel']==h['keys'][n]['channel']
    assert np.array_equal(positions['literal_control'][1],positions['writer_control'][1])


def run_(t,s,prior):
    z=benchmark(t,s,prior)
    h=apply(t,s,z);meta=plans(h,z)
    h['age']=historical_age(t,h,z)
    outputs={};notes={}
    configs=list(proposals_(h,meta))
    check_controls(configs,h)
    for name,query,params in configs:
        if prior!=PRIOR and name not in (ROLE,FEE,'auto_full','time','reuse','raw','rewritten'):continue
        if name in ('reuse','time','no_search'):params['anchor']=notes[ROLE]['adopt']
        item,detail=act(z,h,meta,query,**params)
        strict(z,item)
        outputs[name]=item;notes[name]=detail
    return outputs,notes


def write_(t,s,prior,items,notes):
    folder=DEST/s/prior
    f=folder/(t+'.json');g=f.with_suffix('.npz')
    bundle={k+'_'+v:a for k,row in notes.items()for v,a in row.items()}
    evidence=returns(t,s)[2]
    x=read(searched(s))['files'][t]
    if not g.exists():save_npz(g,**bundle)
    else:
        with np.load(g,allow_pickle=False)as d:
            for k,v in bundle.items():np.testing.assert_array_equal(v,d[k])
    stats=[]
    for name,log in notes.items():
        result_=items[name]
        sent=result_['asked'][0];hit=result_['observed'][0];active=(result_['step']>0.).any(0)
        stats.append(dict(task=t,arm=name,base=prior,n=len(sent),skip=int((~sent).sum()),
              requested=int(sent.sum()),no_hit=int((sent&~hit).sum()),retained=int((hit&~active).sum()),
              changed=int(active.sum()),distinct=int(len(set(log['action'][sent].tolist()))),units=int(log['cost'].sum())))
    spec=dict(sha=sha(g),evidence=x,prior=prior,info=stats,stage=s)
    if not f.exists():publish(f,spec)
    else:assert read(f)==spec


def suite(t,s):
    outputs={v:absent(benchmark(t,s,v))for v in VOICES}
    for v in (PRIOR,*ON_TOP):
        rows,info=run_(t,s,v)
        write_(t,s,v,rows,info)
        outputs.update({k if v==PRIOR else v+'_'+k:r for k,r in rows.items()})
    return outputs


def setup_(stage):
    return dict(stage=stage,code=sha(Path(__file__)),files=[sha(Path(m.__file__))for m in
          (value_purchases,value_actionloss,value_topicviews,value_trials,value_repoll)],
          controls=[sha(snapshot(INCUMBENTS[v][0],stage))for v in ('strict','global','calendar')],
          receipts=sha(searched(stage)),history=sha(payoff()),incumbents=list(VOICES),primary=ROLE,
          contrast=FEE,seed=SEED,seeds=list(SEEDS),kernel=KERNEL,minimum=ENOUGH,epsilon=EPSILON)


def audit(stage):
    dest=DEST/stage
    info=[];files={}
    m=dest/'complete.json';f=m.with_suffix('.csv')
    for v in (PRIOR,*ON_TOP):
        for t in TASKS:
            g=dest/v/(t+'.json');r=read(g)
            assert r['sha']==sha(g.with_suffix('.npz'))and r['stage']==stage
            files[v+'/'+t]=sha(g)
            info.extend(r['info'])
    if m.exists():
        meta=read(m)
        assert meta['files']==files and meta['source']==sha(snapshot(TRIAL,stage))and meta['table']==sha(f)
    else:publish(m,dict(files=files,source=sha(snapshot(TRIAL,stage)),table=table(f,info),utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    stage=p.parse_args().stage
    freeze(TRIAL,stage,setup_(stage),suite,False)
    audit(stage)
    if stage==CLOSE:review_calibration(TRIAL)
