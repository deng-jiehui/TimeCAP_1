"""Grade exactly the returned text against shared frozen contrasts. The grader never sees the asking arm."""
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
from value_factshelf import (PLACE,STYLES,STAT,BROAD,PHRASING,questions,observed,
               raw as texts_,embed,embedded as proof,mark as located,vectors as memory,
               FEATURES,STAGES,encode_ask)
import value_factshelf
from value_oppose import COMPILE,confirmed,decisions,OLD as BEFORE,FINAL as AFTER
from value_corpusfit import isolate,score,aggregate,MINIMUM
from value_commonread import PENALTY
import value_oppose,value_corpusfit,value_commonread

TAG='tested_contrast_expressions'
VECTOR=META/(TAG+'.json')
STREAMS=(DESK,CROWD)
REPAIRED='tested'
FIRST='initial'
OPEN='all'
GENERIC='vector'
AGE='elapsed'
TOLD='trained'
BLIND='blind'
MODES=(REPAIRED,FIRST,OPEN,GENERIC,AGE,TOLD,BLIND)
DOMAIN=AREA/'responses'


def vocabulary():
    for t,d in confirmed().items():
        for q in d.values():
            for a in ('question','initial','opposite'):
                if q[a]:yield encode_ask(q[a])


def config():
    return dict(script=sha(Path(__file__)),approved=sha(COMPILE),questions=sha(LESSON),model=vi.EMB.name,
       input_hash=sha(Path(value_oppose.__file__)),limit=vi.LIMIT,seed=SEED,seeds=list(SEEDS))


def embed_(physical):
    if physical is None:
        print(len(set(vocabulary())),'independent sentences',flush=True)
        return
    # On ustc the shared model requires physical 0/1, mapped to CUDA 2/3.
    with storage():vi.ingest(TAG,vocabulary(),physical,config())
    print(len(probes()),'verified',flush=True)


@lru_cache(1)
def probes():
    assert read(VECTOR)['spec']['training']==config()
    with storage():return vi.check_vectors(vocabulary(),VECTOR)


def difference(u,v):
    z=u.astype(float)-v
    norm=np.linalg.norm(z)
    return z/norm if norm>1.e-8 else None


@lru_cache(112)
def basis(t,service,mode):
    assert mode in MODES
    if mode==GENERIC:return None
    directions={}
    vec=probes()
    for i,entry in confirmed().get(t,{}).items():
        q=questions(t)[int(i)]
        if q['service']!=service:continue
        if mode==TOLD and q['method']!=SUPERVISED:continue
        if mode==BLIND and q['method']!=VOID:continue
        if mode==FIRST and entry['before']!='conflict':continue
        if mode not in (FIRST,OPEN)and entry['after']!='conflict':continue
        a=entry['question'];b=entry['initial'if mode in (FIRST,OPEN)else'opposite']
        if not a or not b:continue
        x,y=[vec_sig(encode_ask(v))for v in (a,b)]
        direction=difference(vec[x],vec[y])
        if direction is not None:directions[tuple(sorted([x,y]))]=direction
    return np.array(list(directions.values())).reshape(-1,FEATURES)


@lru_cache(3)
def content(s):
    d=texts_(s);v=memory(s)
    return {k:v[vec_sig(r['text'])]for k,r in d.items()if r['text']}


def transform(t,s,stream,mode,ids):
    # Only content and stream enter this representation, irrespective of the originating terms.
    V=content(s)
    X=np.stack([V[k]for k in ids]).astype(float)
    B=basis(t,stream,mode)
    return X if B is None else X@B.T


@lru_cache(128)
def candidates(t,s,stream,mode):
    z=observed(t,s);qq=questions(t)
    if mode==AGE:available=texts_(s)
    else:available=content(s)
    service=np.asarray([j for j,q in enumerate(qq)if q['service']==stream],int)
    groups=defaultdict(list)
    # Charge only one observation per time for training. Repeated answers are identical.
    for i,cols in enumerate(z['code'][:,service]):
        for j,k in zip(service,cols):
            if k and k in available:groups[i,str(k)].append(int(j))
    if not groups:return None
    order=sorted(groups);idx=np.array([i for i,k in order])
    ids=[k for i,k in order]
    ix=[];actions=[];material=[]
    for num,((i,k),row)in enumerate(zip(order,ids)):
        assert k==row
        positions=groups[i,k];ix.extend([i]*len(positions));actions.extend(positions)
        material.extend([num]*len(positions))
        assert np.unique(z['age'][i,positions]).size==1
    if mode==AGE:
        x=np.log1p(np.asarray([z['age'][i,groups[i,k][0]]for i,k in order]))[:,None]
    else:x=transform(t,s,stream,mode,ids)
    assert np.isfinite(x).all()
    n=len(z['ids']);m=x.shape[1]
    available_=np.zeros(n,bool);means=np.zeros((n,m))
    for i in np.unique(idx):
        distinct=np.unique(x[idx==i],axis=0)
        if len(distinct)and m:
            means[i]=distinct.mean(0);available_[i]=True
    return dict(row=idx,offer=x,pooled=means,possible=available_,i=np.asarray(ix),
                j=np.asarray(actions),index=np.asarray(material),width=m)


def origin_fit(t,y,p,design,a,mode,stream):
    old=candidates(t,TRAIN,stream,mode)
    if old is None:return None
    ids=a[old['possible'][a]]
    if len(ids)<MINIMUM:return None
    assert np.min(y[ids])>=0
    return isolate(p[ids],design[ids],y[ids],old['pooled'][ids])


def infer_stream(t,s,mode,z,stream):
    train=state(t,TRAIN);memo=training_log(t);episodes=memo['episodes']
    p=train['p'].mean(0);c=controls(train)
    y=np.full(len(p),-1,int);y[episodes]=memo['truth']
    before=candidates(t,s,stream,mode)
    if before is None:return None
    batches=list(partitions(train,episodes))if s==TRAIN else [(episodes,np.arange(len(z['ids'])))]
    k=p.shape[-1];r=np.zeros((len(before['row']),k))
    ok=np.zeros(len(r),bool);ctx=controls(z);log=[]
    for a,b in batches:
        start=int(z['times'][b[0]])
        assert int(train['end'][a].max())<start
        assert all(q['stop']<=start for q in briefs()[t])
        matrix=origin_fit(t,y,p,c,a,mode,stream)
        if matrix is None:continue
        idx=np.isin(before['row'],b)
        if not idx.any():continue
        target=before['row'][idx]
        r[idx]=score(matrix,before['offer'][idx],ctx[target],k)
        ok[idx]=True
        log.append(dict(t=start,n=len(a),through=int(train['end'][a].max()),entries=len(target)))
    return before,r,ok,log


def build(t,s,mode):
    z=state(t,s)if s==TRAIN else origin(t,s,PRIMARY)
    requests=observed(t,s);m=training_log(t)
    rows=m['example']if s==TRAIN else np.arange(len(z['ids']))
    k=z['p'].shape[-1]
    hits=requests['cost']>0
    x=np.zeros(hits.shape+(k,));ok=np.zeros_like(hits)
    evidence={}
    if t in informative():
        for stream in STREAMS:
            values=infer_stream(t,s,mode,z,stream)
            if values is None:continue
            d,moves,used,log=values
            x[d['i'],d['j']]=moves[d['index']]
            ok[d['i'],d['j']]=used[d['index']]
            evidence[stream]=dict(width=d['width'],retrieved=len(d['i']),unique=len(used),
                                    available=int(used.sum()),chronology=log)
    assert np.all(~ok|hits)and not np.any(x[~ok])and np.max(np.abs(x),initial=0.)<=MAXIMUM+EPSILON
    packet=dict(ids=z['ids'][rows],prob=z['p'][:,rows].mean(0),end=z['end'][rows],cut=z['times'][rows],
            ix=rows,active=ok[rows],hit=hits[rows],delta=x[rows],cost=requests['cost'][rows])
    if s==TRAIN:
        y=np.full(len(z['ix']),-1,int);y[m['episodes']]=m['truth']
        if hits.shape[1]:u,g=evaluate(z,rows,x[rows],y)
        else:u=g=np.zeros((len(rows),0))
        packet.update(net=g,brier=u)
    return packet,evidence


def note(s,mode):return DOMAIN/mode/s/'complete.json'


def pre(s,mode):
    return dict(code=sha(Path(__file__)),training=sha(located(TRAIN)),prediction=sha(located(s)),
      training_vectors=sha(proof(TRAIN)),new=sha(proof(s)),axis=sha(VECTOR),method=mode,stage=s,
      basis=sha(COMPILE),fit=sha(payoff()),ridge=PENALTY,cap=MAXIMUM,batch=UNIT,seed=SEED,seeds=list(SEEDS),
      modules=[sha(Path(v.__file__))for v in (value_corpusfit,value_factbrief,value_factshelf,value_oppose)])


def run(s,mode):
    tic=monotonic();cfg=pre(s,mode);flag=note(s,mode)
    if flag.exists():
        assert read(flag)['spec']==cfg
        return
    assert not(OUT/'frozen.json').exists()
    inputs={}
    for t in TASKS:
        q=flag.parent/(t+'.json');f=q.with_suffix('.npz')
        if not q.exists():
            v,details=build(t,s,mode)
            if not f.exists():save_npz(f,**v)
            else:
                with np.load(f,allow_pickle=False)as a:
                    for k,r in v.items():np.testing.assert_array_equal(r,a[k])
            publish(q,dict(spec=cfg,signature=sha(f),details=details))
        assert read(q)['spec']==cfg and sha(f)==read(q)['signature']
        inputs[t]=sha(q)
    publish(flag,dict(spec=cfg,files=inputs,utc=utc(),seconds=monotonic()-tic))
    print(utc(),mode,s,len(inputs),'tasks',round(monotonic()-tic,1),flush=True)
    candidates.cache_clear()


@lru_cache(48)
def signals(t,s,mode):
    q=note(s,mode).parent/(t+'.json');f=q.with_suffix('.npz');a=read(note(s,mode))
    assert a['spec']==pre(s,mode)and sha(q)==a['files'][t]and read(q)['signature']==sha(f)
    with np.load(f,allow_pickle=False)as v:return dict(v)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=['embed','score'])
    p.add_argument('--stages',nargs='+',choices=STAGES,default=[TRAIN,CLOSE])
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=='embed':embed_(a.physical)
    else:
        for m in a.modes:
            for s in a.stages:run(s,m)
