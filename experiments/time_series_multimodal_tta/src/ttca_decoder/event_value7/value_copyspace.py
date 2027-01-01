"""Question-independent body vectors for exact receipt panels and the wider training action set.

One paid unit is an intact article version or one ordered series of up to 32 public remarks.
Materialized alternatives are for historical policy learning and for replay. They must not be
made visible to the policy that decides which of the alternatives to buy.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,CACHE)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_purchasestudy import TRIAL as STUDY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_invoice import TRIAL as PAIR,ROOTPAY,TESTS,FACTOR,STRONG
from value_topicviews import (ALL,USUAL,DESK,CROWD,DIGITS,PLAIN,load as topics,mark as searched,press,
                panel,stemming,match,open_terms)
from value_streamtext import verify as word_index,MARK as INDEX
from value_speechbank import articles,SIGN as RELEASES,signature
from value_forumposts import connection
from value_skills import logits
from scipy.special import softmax
from itertools import combinations,chain,product
from hashlib import sha256
import csv,re,json
import value_assimilate,value_trials,value_invoice,value_topicviews,value_streamtext,value_actionloss
from value_exposure import (profile,identify,context,action,EQUAL,DIRECT,CELLS,LOCK as WITNESSES)
from value_leadjudge import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,MODEL_CACHE)
import value_exposure,value_leadjudge
from datetime import datetime,timezone
from value_samecopy import (ROOT,WIDTH,load as archive,manifest,signed,survey,ANGLE,TEXT,EMBARGO,FIT)
from value_pairs import align,reference as interval,save_summary,REPS,BLOCKS,time_blocks,evaluator,CLOCK
from value_data import matrices
from value_factorials import comparisons
import value_samecopy,value_pairs,value_factorials
from value_actionloss import partitions,control
from value_pagefit import gain as regression
from value_speechbank import BLOCK as STOPWORDS
import value_pagefit
from value_commonread import (AGE,WORDS,LEARNED,SEMANTIC,FULL,SOFT,RESIDUAL,BASIC,NEURAL,NAMES,
     PENALTY,SMALL,NEUTRAL,PLAN,approval,prior_log,propose,label)
import value_commonread
from value_samecopy import public as collect,social as comments,HIDDEN as PRIVATE
from value_precursor import vi,storage,Vectors,META,DB
from value_index import signature as vec_sig
from value_exposure import LOCK as FORENSIC
import value_index,value_precursor

DEST=ROOT/'space'
VAULT=PRIVATE/'vectors'
SHORT='delivered'
LONG='potential'
POOL=(SHORT,LONG)
FEATURES=1024


def stamp(s):return DEST/(s+'.json')
def file(s):return VAULT/(s+'.json')
def key(s,b):return 'same_copy_'+s+'_'+b
def bound(s,b):return META/(key(s,b)+'.json')


def plan(s):
    return dict(code=sha(Path(__file__)),archive=sha(searched(s)),revision=sha(manifest(s)),stage=s,
           news=sha(RELEASES),opinions=sha(INDEX),service=list(TEXT),width=WIDTH,seed=SEED,
           locator=sha(Path(value_exposure.__file__)),reader=sha(Path(value_samecopy.__file__)))


def eligible(k):
    return k['side']==PLAIN and k['channel']in TEXT


def coordinates(t,s,c,q,post,items,headings):
    h=context(t,s);info=h['material'];rows=[];bills=[];memory={}
    for j,query in enumerate(h['keys']):
        if not eligible(query):continue
        for i in np.flatnonzero(info['hit'][:,j]):
            n=int(info['bill'][i,j])
            kind,ix=identify(c,q,h,int(i),j,n)
            assert len(ix)==n
            location=digest([kind,ix])
            if location not in items:
                if kind==CROWD:
                    body=comments(post,q,ix,int(h['clock'][i]))
                    items[location]=dict(channel=kind,ids=list(ix),text=body)
                else:
                    headings.add(ix[0])
                    items[location]=dict(channel=kind,ids=list(ix))
            if kind==CROWD:assert int(q['at'][ix[0]])<int(h['clock'][i])
            else:assert int(press()['time'][ix[0]])<int(h['clock'][i])
            rows.append([int(i),int(j),location])
            bills.append(n)
            memory.setdefault(int(i),set()).add(location)
    return dict(n=len(h['clock']),actions=len(h['keys']),trials=len(rows),paid=sum(bills),rows=rows,
          distinct=sum(map(len,memory.values())),uid=digest(h['ids'].tolist()))


def collect_(s):
    tic=monotonic();cfg=plan(s)
    if stamp(s).exists():
        unpack(s)
        return
    assert not(OUT/'frozen.json').exists()
    lines={};items={};headings=set()
    with open_terms()as (c,q),connection()as db:
        for t in TASKS:
            lines[t]=coordinates(t,s,c,q,db,items,headings)
            row=lines[t]
            print(utc(),s,t,row['trials'],row['distinct'],len(items),round(monotonic()-tic,1),flush=True)
    public=collect(headings)
    for d in items.values():
        if d['channel']==DESK:d['text']=public[d['ids'][0]]
        assert len(d['text'])<=WIDTH
    a=archive(s)
    matches=0
    for k,d in a['materials'].items():
        h=digest([d['service'],d['positions']])
        if h in items:
            assert a['quotes'][k]==items[h]['text']
            matches+=1
        else:assert d['service']==CROWD and s!=TRAIN
    data_=dict(items=items,lines=lines)
    if file(s).exists():assert digest(read(file(s)))==digest(data_)
    else:publish(file(s),data_)
    file(s).chmod(0o600)
    report={t:{k:x for k,x in v.items()if k!='rows'}for t,v in lines.items()}
    meta=dict(spec=cfg,hash=sha(file(s)),tasks=report,receipts=len(items),direct=matches,
            unique=len({d['text']for d in items.values()}),seconds=monotonic()-tic,utc=utc())
    publish(stamp(s),meta)
    print(utc(),s,'receipts',len(items),'unique',meta['unique'],'matches',matches,flush=True)


@lru_cache(3)
def unpack(s):
    a=read(stamp(s))
    assert a['spec']==plan(s)and a['hash']==sha(file(s))
    return read(file(s))


def texts(s,b):
    if b==SHORT:
        for v in archive(s)['quotes'].values():
            if v:yield v
    else:
        assert b==LONG
        for v in unpack(s)['items'].values():
            if v['text']:yield v['text']


def cfg(s,b):
    src=manifest(s)if b==SHORT else stamp(s)
    return dict(code=sha(Path(__file__)),source=sha(src),seed=SEED,model=vi.EMB.name,limit=vi.LIMIT,
         pool=b,stage=s,format='sanitized public excerpt',engine=sha(Path(vi.__file__)))


def embed(s,b,physical):
    if physical is None:
        print(s,b,len(set(texts(s,b))),flush=True)
        return
    # Only physical RTX 3090 slots 0 and 1, mapped to CUDA 2 and 3 on ustc.
    with storage():vi.ingest(key(s,b),texts(s,b),physical,cfg(s,b))


@lru_cache(6)
def vectors(s,b):
    mark=bound(s,b)
    assert read(mark)['spec']['training']==cfg(s,b)
    with storage():v=vi.check_vectors(texts(s,b),mark)
    assert all(a.shape==(FEATURES,)and np.isfinite(a).all()for a in v.values())
    return v


@lru_cache(3)
def narrow(s):
    v=vectors(s,SHORT)
    return {k:v[vec_sig(text)]for k,text in archive(s)['quotes'].items()if text}


@lru_cache(3)
def wide(s):
    v=vectors(s,LONG)
    return {k:v[vec_sig(row['text'])]for k,row in unpack(s)['items'].items()if row['text']}


def check(s,b):
    f=DEST/('verified_'+key(s,b)+'.json')
    tic=monotonic()
    v=(narrow if b==SHORT else wide)(s)
    a=read(bound(s,b))
    r=dict(source=sha(bound(s,b)),rows=len(v),model=vi.EMB.name,checksum=a['checksum'])
    if f.exists():assert read(f)['content']==r
    else:publish(f,dict(content=r,seconds=monotonic()-tic,utc=utc()))
    print(s,b,len(v),'verified receipts',flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('command',choices=('collect','embed','check'))
    p.add_argument('stages',nargs='+',choices=[TRAIN,*PHASES])
    p.add_argument('--pool',nargs='+',choices=POOL,default=POOL)
    p.add_argument('--physical',type=int,choices=[0,1])
    a=p.parse_args()
    for s in a.stages:
        if a.command=='collect':collect_(s)
        else:
            for b in a.pool:
                if a.command=='check':check(s,b)
                else:embed(s,b,a.physical)
