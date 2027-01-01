"""Distinct evidence channels. Topic scores are lexical measurements, not assertions of a verified event."""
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

STORE=SPACE/'readings'
FIELDS=('strength','persistence','direction','activity','dispersion','novelty')
USUAL=32
LEN=DAY
COST='one document or a capped panel from one service'
VIEW=('fit','cal','review')
BLACKLIST=set('stocktwits intraday nyc san francisco york city houston forecast station outlook forecasted update issued'.split())
POINT='all words'
ALL=("<latest>",)
HEADER_ONLY='title'
PLAIN='body'
DESC='event concentration'
RATE='signed tone'
SOURCE='archived measurement'


def clean_terms(text):
    return tuple(sorted(set(a for a in re.findall('[a-z][a-z0-9]+',str(text).lower())
                  if a not in BLOCK and a not in BLACKLIST)))


def stemming(wd):
    # A suffix rule applied independently of the archive's date or document counts.
    for suffix in ('ies','ing','ed','es','s'):
        if wd.endswith(suffix)and len(wd)>len(suffix)+3:return wd[:-len(suffix)]+('y'if suffix=='ies'else '')
    return wd


@lru_cache(1)
def lookup():
    table=defaultdict(list)
    for i,term in enumerate(press()['tokens']):table[stemming(term)].append(i)
    return table


def zeros(n):
    return dict(at=np.zeros(n,np.int64),id=np.full(n,-1,'i8'),raw=np.full((n,len(FIELDS)),np.nan),
            bill=np.zeros(n,'i4'),available=np.zeros(n,'i4'),hit=np.zeros(n,bool),
            span=np.full(n,np.nan),latest=np.full(n,-1,'i8'))


@lru_cache(22)
def subset(t,stage):
    d=press();z=state(t,stage);index=layout(t)
    rows=[];ptr=[0]
    for i,cut in zip(z['ix'],z['times']):
        assert (d['time'][index[i]]<cut).all()
        rows.extend(index[i].tolist());ptr.append(len(rows))
    raw=np.asarray(rows,int)
    # Doc ids only address the sparse table. Ties are ordered by public text fingerprints.
    return np.asarray(ptr),raw


def frequencies(rows,words,which):
    doc=press()
    count=np.zeros((len(rows),len(words)),np.float32)
    for j,a in enumerate(words):
        selected=lookup().get(a,())
        if selected:count[:,j]=doc[which][rows,:][:,list(selected)].sum(1).A1
    return count


def issued(t,s,words,which=PLAIN):
    d=press();ptr,rows=subset(t,s);z=state(t,s)
    out=zeros(len(z['ix']))
    n=np.diff(ptr)
    out['available'][:]=n
    if not words:return out
    terms=tuple(sorted(set(stemming(a)for a in words)))
    hits=frequencies(rows,terms,which)
    seen=(hits>0.).sum(1)
    counts=hits.sum(1).astype(float)
    age=(np.repeat(z['times'],n)-d['time'][rows])/DAY
    assert np.all(age>0.)
    # Header-only ranking has no access to article length, body vocabulary or body-derived ranks.
    length=d['length'][rows].astype(float)if which==PLAIN else np.ones(len(rows))*100.
    degree=seen/len(terms)
    intensity=counts/(1.+length/1000.)
    raw=np.log1p(intensity)
    news=degree*np.exp(-age)
    score=degree+.2*raw+.1*news
    for i,(start,end)in enumerate(zip(ptr[:-1],ptr[1:])):
        sl=slice(start,end)
        if start==end or np.max(seen[sl])==0:continue
        sel=np.flatnonzero(score[sl]==np.max(score[sl]))+start
        j=min(sel,key=lambda a:(-int(d['time'][rows[a]]),str(d['refs'][rows[a]])))
        k=rows[j]
        out['at'][i]=int(d['time'][k]);out['hit'][i]=True
        out['id'][i]=k;out['latest'][i]=k
        out['bill'][i]=1
        out['raw'][i]=(raw[j]*degree[j],degree[j],np.nan,counts[j],np.nan,news[j])
        out['span'][i]=age[j]*DAY
    return out


def panel(at,v,cut):
    assert len(at)==len(v) and len(v)>0 and np.all(at<cut)
    age=cut-at
    assert np.all(age>0)
    duration=(age[-1]+60.)/H
    known=np.sum(v!=0)
    tilt=v.sum()/(known+3.)
    freshness=np.mean(np.exp(-age/H))
    polar=np.abs(tilt)
    return (np.log1p(len(v)/duration),known/len(v),tilt,np.log1p(len(v)),polar,freshness)


def participants(db,q,clock,terms,cap=USUAL):
    out=zeros(len(clock));unfiltered=terms==ALL
    if not unfiltered and not terms:return out
    for i,cut in enumerate(clock):
        a,b=scope(q,int(cut),LEN)
        out['available'][i]=b-a
        found=match(db,q,int(cut),None if unfiltered else ' '.join(terms),span=LEN,cap=cap)
        if not len(found):continue
        at=q['at'][found];y=q['vote'][found]
        out['at'][i]=at[0];out['hit'][i]=True
        out['id'][i]=found[-1];out['latest'][i]=found[0];out['bill'][i]=len(found)
        out['raw'][i]=panel(at,y,cut)
        out['span'][i]=cut-at[-1]
    return out

def numeric_query(line):
    """Adapter only. No proxy is silently substituted for an unmatched subject such as a cash index."""
    tokens=set(re.findall('[a-z]+',line.lower()))
    subjects=[x for x in EXTRA if x.lower()in tokens]
    if len(subjects)!=1:return
    symbol=subjects[0]
    if {'nikkei','breadth','option','flow'}&tokens:return
    spans=set(int(m)for m in re.findall(r'\b(\d+)[ -]*(?:m|min|mins|minute|minutes)\b',line.lower()))
    if len(spans)>1:return
    span=next(iter(spans),0)
    if span not in (0,5,15,30,60):return
    if 'volume'in tokens:
        if symbol!=PHRASE.split()[0]:return
        field=('volume percentile'if 'percentile'in tokens else
               'volume versus average'if tokens&{'relative','spike','surge','exhaustion','average'}else 'volume')
        return PHRASE+'/'+str(span),field
    if {'volatility','vol'}&tokens:measure='realized variation'
    elif {'ret','returns','return','drop','change','gain','move','decline'}&tokens:
        measure=PCTL if 'percentile'in tokens else CHANGE
    elif {'high','low'}<=tokens:measure='high minus low'
    else:return
    return symbol+'/'+str(span),measure


@lru_cache(1)
def percentile():
    answer={};prev=defaultdict(list)
    for cut,records in sorted(catalog().items(),key=lambda x:int(x[0])):
        for key,r in records.items():
            if 'volume' not in r['values']:continue
            x=r['values']['volume'];h=prev[key][-value_baskets.NOBS:]
            if len(h)>=value_baskets.WARM:
                assert h[-1][0]<int(cut)
                old=np.asarray([p for _,p in h])
                answer[cut,key]=float(np.mean((old<x)+.5*(old==x)))
            prev[key].append((int(cut),x))
    return answer


def observed(clock,request_):
    out=zeros(len(clock))
    if not request_:return out
    key,field=request_
    for i,cut in enumerate(clock):
        stamp=str(cut);r=catalog().get(stamp,{}).get(key)
        if r is None:continue
        assert not r['repeated'] and r['at']<int(cut)
        out['available'][i]=1
        y=(percentile().get((stamp,key))if field=='volume percentile'else r['values'].get(field))
        if y is None:continue
        out['raw'][i,0]=y
        out['hit'][i]=True
        out['at'][i]=r['at']
        out['id'][i]=int(r['receipt'][:14],16)
        out['latest'][i]=out['id'][i]
        out['bill'][i]=r['cost']
        out['span'][i]=int(cut)-r['at']
    return out


def offers(t):
    rows=[]
    for j,row in enumerate(candidates()):
        if row['task']!=t:continue
        for v in AGENDA:
            stage=row['initial'if v==ISSUE else 'result']
            if stage!='search':continue
            text=row[v]
            channel=row['family']
            if channel==DIGITS:key=numeric_query(text)
            else:key=clean_terms(text)
            if not key:continue
            rows.append(dict(**row,item=j,source=v,key=list(key),search=text))
    if CROWD in book().get(t,{}):
        rows.append(dict(task=t,family=CROWD,side=-1,style=-1,method='automatic',initial='search',
               subject='',result='search',language='',item=-1,source='automatic',key=list(ALL),search='latest'))
    return rows


def choose(t):
    cases=offers(t)
    sub={};actions=[]
    for row in cases:
        # Unigram order is immaterial. Do not charge generation seeds for identical lexical requests.
        for channel in ((PLAIN,HEADER_ONLY)if row['family']==DESK else (PLAIN,)):
            key=(row['family'],tuple(row['key']),channel)
            row[channel]=sub.setdefault(key,len(sub))
    return list(sub),cases


def target(t,stage):return STORE/stage/(t+'.json')


def mark(stage):return STORE/stage/'complete.json'


def settings(stage):
    return dict(stage=stage,clock=sha(SETUP),seed=SEED,seeds=list(SEEDS),controls=sha(STAMP),
           reads=[sha(ticket(k))for k in AGENDA],inputs=[sha(f)for f in (NOTEBOOK,SOCIAL,RELEASES)],
           code=sha(Path(__file__)),window=LEN,limit=USUAL,fields=list(FIELDS),cost=COST,
           modules=[sha(Path(m.__file__))for m in (value_briefing,value_streamtext,value_speechbank,value_baskets)])


def send(t,s,task,clock,db,q):
    family,key,side=task
    if family==DESK:return issued(t,s,key,side)
    elif family==CROWD:return participants(db,q,clock,key)
    elif family==DIGITS:return observed(clock,key)
    raise ValueError(family)


def compute(t,s,db,idx,cache):
    now=monotonic()
    addresses,cases=choose(t)
    z=state(t,s);clock=z['times']
    log=[];answers=[]
    for a,task in enumerate(addresses):
        family,terms,side=task
        key=(family,terms,side,digest(clock.tolist()),t if family==DESK else '')
        if key not in cache:cache[key]=send(t,s,task,clock,db,idx)
        view=cache[key]
        assert np.array_equal(view['hit'],view['at']>0)
        assert np.all(view['at'][view['hit']]<clock[view['hit']])
        assert np.all(view['bill'][~view['hit']]==0)
        assert np.isfinite(view['raw'][view['hit'],0]).all()and not np.isfinite(view['raw'][~view['hit']]).any()
        answers.append(view)
        log.append(dict(index=a,channel=family,words=list(terms),side=side,hits=int(view['hit'].sum()),
                   units=int(view['bill'].sum()),covered=int(np.sum(view['available']>0))))
    if not answers:
        bundle={k:np.empty((len(v),0)+v.shape[1:],v.dtype)for k,v in zeros(len(clock)).items()}
    else:bundle={k:np.stack([v[k]for v in answers],axis=1)for k in answers[0]}
    bundle.update(ids=z['ids'],ix=z['ix'],clock=clock)
    flag=target(t,s);path=flag.with_suffix('.npz')
    if not path.exists():save_npz(path,**bundle)
    else:
        with np.load(path,allow_pickle=False)as prev:
            for k,v in bundle.items():np.testing.assert_array_equal(v,prev[k])
    publish(flag,dict(spec=settings(s),keys=log,arms=cases,sha=sha(path),seconds=monotonic()-now,utc=utc()))
    print(utc(),s,t,len(cases),len(addresses),int(bundle['hit'].sum()),'seconds',round(monotonic()-now,1),flush=True)


def run(stages):
    todo=[]
    for s in stages:
        if mark(s).exists():
            for t in TASKS:load(t,s)
            continue
        todo.append(s)
    if not todo:return
    assert not (OUT/'frozen.json').exists()
    with open_terms()as (db,idx):
        for s in todo:
            tic=monotonic();cache={};files={}
            for t in TASKS:
                f=target(t,s)
                if not f.exists():compute(t,s,db,idx,cache)
                note=read(f)
                assert note['spec']==settings(s)and note['sha']==sha(f.with_suffix('.npz'))
                files[t]=sha(f)
            publish(mark(s),dict(spec=settings(s),files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(21)
def load(t,s):
    p=mark(s);q=target(t,s)
    note=read(p);meta=read(q)
    assert note['spec']==meta['spec']==settings(s) and note['files'][t]==sha(q)
    assert meta['sha']==sha(q.with_suffix('.npz'))
    with np.load(q.with_suffix('.npz'),allow_pickle=False)as d:f=dict(d)
    np.testing.assert_array_equal(f['ids'],state(t,s)['ids'])
    return meta['arms'],meta['keys'],f


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',choices=VIEW,nargs='+')
    run(p.parse_args().stages)
