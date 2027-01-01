"""Estimate what the body means for a forecast without passing the query or scores to the reader.

For the wide design, train on one mean of distinct responses per historical origin. An action bank
containing duplicated queries cannot multiply the number of observations. After a future query the
reader uses only the purchased body. Information common to the date and prior is projected away.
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
from value_copyspace import (vectors,bound as embedded,stamp as index_map,SHORT,LONG,
           narrow,wide,unpack,FEATURES,eligible)
import value_copyspace

MEAN='mean'
SAMPLED='assigned'
BOTH=(MEAN,SAMPLED)
CENTER=6.
TOL=1.e-9
MINIMUM=12
CUT=ROOT/'language'
STRONG='selective'
WEAK='all'
POST=(STRONG,WEAK)


def isolate(p,c,y,base):
    """Fit a pointwise map. A later origin cannot depend on the other available alternatives."""
    n,d=base.shape;k=p.shape[-1]
    if n<MINIMUM:return None
    assert len(p)==len(y)==len(c)==n and np.isfinite(base).all()
    ridge=np.diag([TOL]+[CENTER]*(c.shape[1]-1))
    offset=np.linalg.solve(c.T@c+ridge,c.T@base)
    u=base-c@offset
    trace=np.mean((u*u).sum(1))**.5
    if trace<TOL:return None
    u/=trace
    # Exact reduction of the penalized problem to the training row span.
    w,v=np.linalg.eigh(u@u.T)
    support=w>TOL
    design=v[:,support]*np.sqrt(w[support])
    params=regression(design,y,logits(p),PENALTY)
    coef=(u.T@v[:,support])@(params/np.sqrt(w[support])[:,None])/trace
    assert coef.shape==(d,k)
    np.testing.assert_allclose((base-c@offset)@coef,design@params,atol=1.e-8,rtol=1.e-8)
    return coef,offset@coef


def score(m,r,c,k):
    if m is None:return np.zeros((len(c),k))
    coeff,intercept=m
    q=r@coeff-c@intercept
    return q/np.maximum(1.,abs(q).max(-1,keepdims=True)/MAXIMUM)


def aggregate(keys,vectors_):
    # Match by unique visible text and average in deterministic byte order.
    kept={sha256(vectors_[k].tobytes()).digest():vectors_[k]for k in keys if k and k in vectors_}
    if not kept:return None
    return np.stack([kept[k]for k in sorted(kept)]).astype(float).mean(0)


@lru_cache(28)
def samples(t,stream,schema):
    z=state(t,TRAIN);n=len(z['ids'])
    earlier=training_log(t)['episodes']
    assert t in informative()
    assert z['end'][earlier].max()<state(t,CLOSE)['times'].min()
    y=np.full(n,-1,int)
    y[earlier]=training(t)[z['ix'][earlier]]
    idx=defaultdict(list)
    if schema==SAMPLED:
        v=narrow(TRAIN)
        keys=archive(TRAIN)['lines'][t].get(FIT+'_'+stream,[])
        for i,k in enumerate(keys):
            if k:idx[i].append(k)
    else:
        assert schema==MEAN
        v=wide(TRAIN)
        d=unpack(TRAIN)
        assert d['lines'][t]['uid']==digest(z['ids'].tolist())
        for i,_,k in d['lines'][t]['rows']:
            if d['items'][k]['channel']==stream:idx[i].append(k)
    r=np.zeros((n,FEATURES));ok=np.zeros(n,bool)
    for i,keys in idx.items():
        vec=aggregate(keys,v)
        if vec is not None:r[i]=vec;ok[i]=True
    return dict(z=z,settled=earlier,p=z['p'].mean(0),y=y,d=controls(z),observed=ok,vec=r)


def learn(obj,ix,cut):
    a=ix[obj['observed'][ix]]
    assert (obj['y'][a]>=0).all()and np.all(obj['z']['end'][a]<cut)
    return isolate(obj['p'][a],obj['d'][a],obj['y'][a],obj['vec'][a])


@lru_cache(28)
def audit(t,service,schema):
    x=samples(t,service,schema)
    z=x['z'];k=x['p'].shape[-1]
    count=0;gain=0.;net=0.
    for past,items in partitions(z,x['settled']):
        pred=learn(x,past,z['times'][items[0]])
        usable=items[x['observed'][items]]
        if not len(usable)or pred is None:continue
        change=score(pred,x['vec'][usable],x['d'][usable],k)
        b,f=evaluate(z,usable,change[:,None,:],x['y'])
        count+=len(usable);gain+=float(b.sum());net+=float(f.sum())
    return dict(task=t,stream=service,schema=schema,
          n=int(x['observed'][x['settled']].sum()),forward=count,brier=gain,net=net,
          approved=bool(gain>EPSILON and net>=-EPSILON and count>=MINIMUM))


def universe(t,s):
    d=archive(s);book=defaultdict(set);v=narrow(s)
    for keys in d['lines'][t].values():
        for i,key in enumerate(keys):
            if key and key in v:book[d['materials'][key]['service']].add((i,key))
    return book,v


def represent(t,s,z,schema):
    book,v=universe(t,s)
    rows={};report=[]
    for stream,values in sorted(book.items()):
        items=sorted(values);x=samples(t,stream,schema)
        k=x['p'].shape[-1]
        fit=learn(x,x['settled'],z['times'].min())
        info=audit(t,stream,schema)
        ix=np.asarray([i for i,_ in items])
        content=np.stack([v[k]for i,k in items]).astype(float)
        signal=score(fit,content,controls(z)[ix],k)
        for pair,a in zip(items,signal,strict=True):rows[pair]=(a,info['approved'])
        report.append(info)
    return rows,report


def issue(t,s,z,predictions,condition):
    q=archive(s);parent=result(PAIR,t,s)
    members={};unique={}
    for label_ in EQUAL:
        prior=pick(parent,label_)
        tags=q['lines'][t][label_]
        movement=np.zeros_like(z['p'][0])
        for i,tag in enumerate(tags):
            if (i,tag)in predictions:
                value,credible=predictions[i,tag]
                if credible or condition==WEAK:movement[i]=value
        np.testing.assert_array_equal(prior['observed'][0],[bool(k)for k in tags])
        out=delivery(z,prior['request'][0],prior['asked'][0],prior['observed'][0],movement)
        for i,tag in enumerate(tags):
            if not tag:continue
            key=(i,q['materials'][tag]['service'],q['quotes'][tag])
            prev=unique.setdefault(key,out['p'][:,i])
            np.testing.assert_allclose(prev,out['p'][:,i],atol=1.e-13,rtol=0.)
        strict(z,out)
        members[label_]=out
    return members


def spec(s,schema):
    return dict(code=sha(Path(__file__)),stage=s,test=sha(embedded(s,SHORT)),train=sha(embedded(TRAIN,
             SHORT if schema==SAMPLED else LONG)),design=sha(snapshot(PAIR,s)),schema=schema,
         ridge=PENALTY,control=CENTER,minimum=MINIMUM,max_shift=MAXIMUM,
         seed=SEED,seeds=list(SEEDS),dependencies=[sha(Path(m.__file__))for m in
         (value_copyspace,value_commonread,value_pagefit,value_assimilate,value_actionloss)])


def name(schema,condition):return 'corpusfit_'+schema+'_'+condition


def run(s,schema):
    cfg=spec(s,schema)
    @lru_cache(7)
    def assemble(t,stage):return represent(t,stage,origin(t,stage,PRIMARY),schema)
    for condition in POST:
        method=name(schema,condition)
        def suite(t,stage):
            z=origin(t,stage,PRIMARY)
            predictions,details=assemble(t,stage)
            f=CUT/schema/stage/(t+'.json');meta=dict(spec=cfg,details=details)
            if f.exists():assert read(f)==meta
            else:publish(f,meta)
            current={k:absent(origin(t,stage,k))for k in (PRIOR,PRIMARY)}
            return current|issue(t,stage,z,predictions,condition)
        freeze(method,s,cfg|dict(rule=condition),suite,False)
        if s==CLOSE:review_calibration(method)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES)
    p.add_argument('schema',choices=BOTH,nargs='+')
    a=p.parse_args()
    for schema in a.schema:run(a.stage,schema)
