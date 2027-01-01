"""Hypothesize a missing cause, then independently rewrite THAT subject for search. No contemporaneous hits."""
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

ROOT=AREA/'mechanisms'
ISSUE='subject'
FIND='language'
DESK='published'
CROWD='discussion'
DIGITS='quantitative'
AGENDA=(ISSUE,FIND)
DIRECTIONS=('What specific development would *cause* this outcome?',
            'What leading indicator would give advance warning, before that development?',
            'What could overturn a contrary forecast in a few hours? A catalyst, not a general trend.',
            'Which second-order effect might a routine forecaster miss?',
            'Find a distinct process especially near the threshold for this outcome.',
            'What recurring reversal or structural break could end in this outcome?')
FRAME=('Name only one concrete, searchable subject in 2 to 7 English words. '
       'It must be plausible using only already issued materials. '
       'Do not repeat the outcome or describe your reasoning. No dates, invented facts or specific historical events. '
       'Say STOP for a poor fit.')
PHRASES=('Rewrite this exact topic for retrieval in this archive. Replace academic descriptions with 2 to 6 '
         'literal English keywords likely to occur in one relevant document. '
         'Space-separated words, no operators, no commentary. Do not change topic or add a date or place. '
         'Say STOP if impossible.')
REMARKS={
     CROWD:'Time-stamped short public messages about SPY (US equity ETF). May mention other markets. '
           'These messages contain market slang and personal opinions, not verified measurements.',
     DIGITS:'A numerical trading record: stocks, futures, funds, bonds, indices and currencies. '
          'Choose an identifiable instrument or portfolio and a measurable market phenomenon.',
     DESK:'Public news and agency products. Typical channels in the earliest archive: '}


def contacts(t):
    # Offer a stream when it has already begun and only if there is a forecast in its clock range.
    h,z=history(t,'fit')
    types=channels(t,h)
    if types:yield DESK,REMARKS[DESK]+', '.join(types)+'.'
    start=int(z['times'].min())
    if start>read(FINAL)['registry']['first']:yield CROWD,REMARKS[CROWD]
    if any(str(c)in catalog()for c in h['times'].tolist()):yield DIGITS,REMARKS[DIGITS]


def skeleton(t,channel):
    return (SPEC[t]['question']+'\nExisting sources: '+', '.join(data(t)['fields'])+
            '.\nWhat is missing? '+channel)


@lru_cache(1)
def book():
    return {t:dict(contacts(t))if t in informative()else {} for t in TASKS}


def idea(t,channel,aim,question):
    return '\n'.join((skeleton(t,book()[t][channel]),'Outcome to investigate: '+SPEC[t]['classes'][aim]+'.',
              question,FRAME))


def reword(t,channel,subject):
    return '\n'.join((book()[t][channel],'Subject: '+subject,PHRASES))


def label(kind):return ROOT/(kind+'.json')


def proposal(kind):
    f=label(kind)
    x=decode(f,jobs(kind),config(kind))
    for t,queue in x.items():
        for k,out in queue.items():
            for tag,line in out.items():
                a,b=w.decode(line)
                yield t,k,tag,a,b


@lru_cache(2)
def jobs(kind):
    if kind==ISSUE:
        return {t:{key+'_'+str(i):{str(j):idea(t,key,i,q)for j,q in enumerate(DIRECTIONS)}
                  for key in book()[t]for i in range(len(SPEC[t]['classes']))}for t in TASKS}
    q={t:{}for t in TASKS}
    for t,k,j,a,s in proposal(ISSUE):
        channel=k.split('_')[0]
        if a=='search':q[t].setdefault(k,{})[j]=reword(t,channel,s)
    return q


@lru_cache(2)
def config(kind):
    return dict(sources=[sha(f)for f in (NOTEBOOK,SOCIAL,RELEASES,STAMP,SETUP,records('fit'))],
            code=sha(Path(__file__)),model=REVISION,temperature=0.,top_p=1.,seed=SEED,seeds=list(SEEDS),max_tokens=LIMIT,
            system=digest(SYSTEM),catalog=book(),kind=kind,parent=sha(label(ISSUE))if kind!=ISSUE else None,
            tools=[sha(Path(x.__file__))for x in (value_assimilate,value_streamtext,value_speechbank,value_seek,value_baskets,w)])


@lru_cache(1)
def hypotheses():
    y={(t,k,j):(a,v)for t,k,j,a,v in proposal(FIND)}
    items=[]
    for t,k,j,a,v in proposal(ISSUE):
        family,side=k.split('_')
        phase,key=y.get((t,k,j),('not requested',''))
        items.append(dict(task=t,family=family,side=int(side),style=int(j),initial=a,subject=v,
                       result=phase,language=key))
    return items


def run(kind,gpu,inspect):
    q=jobs(kind);spec=config(kind)
    print(utc(),kind,{t:len(v)for t,v in q.items()},len(request(q)[0]))
    if not inspect:
        write(label(kind),spec,q,gpu)
        if label(kind).exists():print(utc(),kind,dict(Counter(a for _,_,_,a,_ in proposal(kind))))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('kind',choices=AGENDA);p.add_argument('--inspect',action='store_true')
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    run(a.kind,a.physical,a.inspect)
