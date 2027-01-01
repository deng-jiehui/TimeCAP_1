"""Run each evolving research question as an actual historical search (including message text)."""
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
from value_actionloss import partitions
from value_seek import write,request,w
from value_recipe import verify as extract
from value_beats import REMARKS
from value_speechbank import BLOCK as STOP
from value_briefing import good as allowed
from value_topicviews import clean_terms
import value_beats,value_seek,value_recipe,value_briefing
from value_factbrief import (LESSON,AREA,VOID,SHIFT,SUPERVISED,METHODS as RECIPES,
        PHASES_ as GENERATORS,OBSERVE,REVERSE,LITERAL,briefs,config as recipe,jobs,answers,ticket)
from value_topicviews import issued,participants
from value_copyspace import (stamp as atlas,unpack,collect,comments,storage,vi,narrow,wide,META,vec_sig)
from value_index import query as encode_ask
from value_samecopy import WIDTH,HIDDEN as PRIVATE
import value_factbrief,value_copyspace,value_samecopy

PLACE=AREA/'answers'
FILES=PRIVATE/'fact'
STAT='statistics'
BROAD='frequent'
STYLES=(*RECIPES,STAT,BROAD)
PHRASING=(OBSERVE,LITERAL)
STAGES=(TRAIN,*PHASES)
SIZE=6
MAX_WORDS=16
WORK='fact_archive'
FEATURES=1024


def index(s):return PLACE/(s+'.json')
def mark(s):return PLACE/s/'complete.json'
def db(s):return FILES/(s+'.json')
def tag(s):return WORK+'_'+s
def embedded(s):return META/(tag(s)+'.json')


def sentence(t,i,method,phase):
    if method in RECIPES:
        a=answers(phase)[t][str(i)]
        return a.get(method,('stop',''))
    current=briefs()[t][i]['proper']
    if phase==REVERSE:
        terms=current['opposition']if method==STAT else current['frequent'][SIZE:]
    else:terms=current['support']if method==STAT else current['frequent']
    if not terms:return 'stop',''
    return 'search',' '.join(terms[:SIZE])


@lru_cache(7)
def questions(t):
    out=[]
    for i,b in enumerate(briefs()[t]):
        for m in STYLES:
            given,u=sentence(t,i,m,OBSERVE)
            other,v=sentence(t,i,m,REVERSE)
            for mode in PHRASING:
                status,text=sentence(t,i,m,mode)
                words=clean_terms(text)
                if status=='search' and (not words or len(words)>MAX_WORDS):status='invalid'
                if given!='search':status=given
                oppose=other=='search'and v!=u and bool(clean_terms(v))
                out.append(dict(idx=i,service=b['service'],aim=b['side'],subject=u,opposite=v,
                   contrast=oppose,status=status,terms=text,words=list(words),method=m,source=mode))
    return out


def descriptions(s):
    return dict(code=sha(Path(__file__)),catalog=sha(LESSON),questions=[sha(ticket(k))for k in GENERATORS],
       stage=s,earlier=sha(atlas(s)),docs=sha(RELEASES),social=sha(INDEX),max_words=MAX_WORDS,numeric=SIZE,
       seed=SEED,seeds=list(SEEDS),limit=WIDTH,order=list(STYLES),source=sha(Path(value_topicviews.__file__)),
       author=sha(Path(value_factbrief.__file__)))


def query(t,s,z,service,words,c,q):
    if service==DESK:return issued(t,s,words)
    assert service==CROWD
    return participants(c,q,z['times'],words)


def locate(t,s,c,q):
    z=state(t,s);words=questions(t);cache={};n=len(z['ids']);m=len(words)
    d=dict(code=np.full((n,m),'',dtype='U64'),time=np.zeros((n,m),'i8'),cost=np.zeros((n,m),'i4'),
           amount=np.full((n,m),np.nan),age=np.full((n,m),np.nan))
    items={}
    empty=0
    for j,choice in enumerate(words):
        if choice['status']!='search':
            empty+=1
            continue
        channel=choice['service'];focus=tuple(choice['words']);k=(channel,focus)
        if k in cache:
            for field in d.values():field[:,j]=field[:,cache[k]]
            continue
        cache[k]=j
        returned=query(t,s,z,channel,focus,c,q)
        ready=returned['hit']
        d['time'][:,j]=returned['at']
        d['cost'][:,j]=returned['bill']
        d['amount'][:,j]=returned['raw'][:,2 if channel==CROWD else 0]
        d['age'][:,j]=returned['span']
        reader=dict(clock=z['times'],material={f:x[:,None]for f,x in returned.items()},
                    keys=[dict(channel=channel,words=list(focus))])
        for i in np.flatnonzero(ready):
            route,ids=identify(c,q,reader,i,0,int(d['cost'][i,j]))
            token=digest([route,ids])
            metadata=dict(channel=route,ids=list(ids))
            assert items.setdefault(token,metadata)==metadata
            d['code'][i,j]=token
    hit=d['code']!=''
    assert np.array_equal(hit,d['cost']>0)and np.array_equal(hit,d['time']>0)
    assert np.all(d['time']<z['times'][:,None])
    assert np.array_equal(hit,np.isfinite(d['age']))and np.array_equal(hit,np.isfinite(d['amount']))
    return d|dict(ids=z['ids'],cut=z['times']),items,dict(invalid=empty,n=n,actions=m,unique=len(cache),
           issued=(m-empty)*n,received=int(hit.sum()),distinct=len(items))


def strings(s,pending,q):
    old=unpack(s)['items'];new=set()
    with connection()as src:
        for k,r in pending.items():
            if k in old:
                assert r['channel']==old[k]['channel']and r['ids']==old[k]['ids']
                r['text']=old[k]['text']
            elif r['channel']==CROWD:
                limit=int(q['at'][r['ids'][0]])+1
                r['text']=comments(src,q,tuple(r['ids']),limit)
            else:
                assert r['channel']==DESK
                new.add(r['ids'][0])
    from_text=collect(new)if new else {}
    for k,rec in pending.items():
        if 'text'not in rec:rec['text']=from_text[rec['ids'][0]]
        assert len(rec['text'])<=WIDTH
    return pending


def run(s):
    tic=monotonic();cfg=descriptions(s);out=mark(s)
    if out.exists():
        assert read(out)['spec']==cfg and sha(db(s))==read(out)['items']
        return
    assert not(OUT/'frozen.json').exists()
    files={};items={}
    with open_terms()as (c,q):
        for t in TASKS:
            meta=out.parent/(t+'.json');f=meta.with_suffix('.npz')
            if not meta.exists():
                prediction,new,info=locate(t,s,c,q)
                if f.exists():
                    with np.load(f,allow_pickle=False)as old:
                        for u,v in prediction.items():np.testing.assert_array_equal(v,old[u])
                else:save_npz(f,**prediction)
                publish(meta,dict(spec=cfg,proof=sha(f),entries=new,report=info,questions=questions(t)))
            x=read(meta);assert x['spec']==cfg and sha(f)==x['proof']and questions(t)==x['questions']
            for k,r in x['entries'].items():assert items.setdefault(k,r)==r
            files[t]=sha(meta)
            print(utc(),t,s,x['report'],round(monotonic()-tic,2),flush=True)
        statements=strings(s,items,q)
    if db(s).exists():assert digest(read(db(s)))==digest(statements)
    else:publish(db(s),statements)
    db(s).chmod(0o600)
    publish(out,dict(spec=cfg,items=sha(db(s)),files=files,records=len(statements),
                texts=len({v['text']for v in statements.values()}),utc=utc(),seconds=monotonic()-tic))


@lru_cache(21)
def observed(t,s):
    f=mark(s).parent/(t+'.json');p=f.with_suffix('.npz')
    done=read(mark(s));ref=read(f)
    assert done['spec']==ref['spec']==descriptions(s)and done['files'][t]==sha(f)and ref['proof']==sha(p)
    assert ref['questions']==questions(t)
    with np.load(p,allow_pickle=False)as d:v=dict(d)
    np.testing.assert_array_equal(v['ids'],state(t,s)['ids'])
    return v


@lru_cache(3)
def raw(s):
    m=read(mark(s));assert m['spec']==descriptions(s)and m['items']==sha(db(s))
    return read(db(s))


def texts(s):
    for t in TASKS:
        for q in questions(t):
            if q['status']!='search':continue
            if q['contrast']:
                for m in ('subject','opposite'):yield encode_ask(q[m])
    for v in raw(s).values():
        if v['text']:yield v['text']


def config(s):
    return dict(code=sha(Path(__file__)),corpus=sha(mark(s)),seed=SEED,stage=s,
                model=vi.EMB.name,limit=vi.LIMIT,version=sha(Path(vi.__file__)))


@lru_cache(3)
def vectors(s):
    assert read(embedded(s))['spec']['training']==config(s)
    with storage():return vi.check_vectors(texts(s),embedded(s))


def embed(s,physical):
    if physical is None:
        print(utc(),s,len(set(texts(s))),'unique texts')
        return
    # Physical 0/1 are CUDA 2/3, with runtime validation in the shared embedding entry point.
    with storage():vi.ingest(tag(s),texts(s),physical,config(s))
    print(len(vectors(s)),'verified',flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=['locate','embed'])
    p.add_argument('stages',nargs='+',choices=STAGES)
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    for s in a.stages:
        if a.action=='locate':run(s)
        else:embed(s,a.physical)
