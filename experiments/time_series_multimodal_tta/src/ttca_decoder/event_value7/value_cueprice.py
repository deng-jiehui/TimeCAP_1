"""Test whether checking a concrete, signed clue can help after reading the topic signal."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY)
from value_topicviews import (press,open_terms,DESK,CROWD,DIGITS,frequencies,stemming,PLAIN,subset,
       zeros,issued)
from value_lexfetch import retrieve as inventory,phase as acquired,address,STAGES,check_result
from value_lexprice import (ledger as ability,TRAINED,prepare as prior_data,observe as prior_read,VARS)
from value_actionloss import infer,measure,UNIT,EPSILON,evaluate,TRAIN,CLOSE,PHASES
from value_assimilate import state,posterior
from value_firmness import origin,PRIOR,PRIMARY
from value_purchases import plans as priced,DYNAMIC,act
from value_backcast import delivery,absent
from value_reachability import band,possible
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from unittest.mock import patch
import value_topicviews,value_lexprice,value_lexfetch,value_actionloss
from value_liveissue import combine,ledger as recent,path as fresh,versions
from value_purchases import value as credibility
from value_lexbid import T0,T1,T2,ALL as POST
from value_topicviews import (clean_terms,open_terms,match,participants,USUAL,LEN,ALL as LATEST,
                     panel,tokenized,lexical)
from value_beats import book
from value_streamtext import MARK as INDEX,scope
from value_forumposts import connection
from value_seek import write,request,w,REVISION,LIMIT,SYSTEM
from value_recipe import verify
import value_liveissue,value_purchases,value_seek,value_recipe,value_streamtext
import re
from value_data import CACHE
from value_actionloss import partitions
from value_speechbank import BLOCK
from value_forumposts import FINAL
from value_entrant import informative
from scipy.sparse import csr_matrix
import value_forumposts
from value_underlay import (ROOT,LOCAL,marker as token_stamp,text_ok,catalogue,orders,counts)
from value_demands import roots as funded
from value_purchases import ENOUGH
from value_actionloss import REGULARIZATION,condition
import value_underlay,value_demands
from value_crosscue import (NOTES,WRITING,READY,ARM,FAKE,HITS,AUTO,FAKEAUTO,COLD,
    MODELS,GROUPS,ANSWER,FLOOR,WORDS,CAP,recipes,lessons,control as mechanical)
from value_livebid import TRIAL as INITIAL,RESEARCH,GRANDFATHER,BASE as AUTOSEARCH
from value_purchases import weights,post_value
from value_actionloss import MAXIMUM
from value_backcast import moved
import value_livebid,value_crosscue
from value_cuefacts import seal as evidence,load as facts,AREA,RULES,MATCH
from value_assimilate import RIDGE
import value_cuefacts

BASE=ROOT/'cue_prices'
FROZEN=BASE/'complete.json'
GAIN='earned'
ALONE='evidence'
FULL='extra'
KEEP='refuse'
SOLO='original'
PREFIX='pooled'
METHODS=(GAIN,FULL,ALONE,KEEP)
CLOSEOUT=1.e-10


def centered(p):
    return np.log(np.maximum(1.e-20,p))-np.log(np.maximum(1.e-20,p)).mean(-1,keepdims=True)


def project(x):
    return x/np.maximum(1.,abs(x).max(-1,keepdims=True)/MAXIMUM)


def estimate(x,d,p,y):
    # One positive curvature step. Negative effects cannot silently reverse the writer's explanation.
    u=p@d.T
    actual=d[:,y].T
    variance=p@(d*d).T-u**2
    score=(x*(actual-u)).sum(0)
    scale=RIDGE+(x*x*variance).sum(0)
    return np.maximum(0.,score/scale)


def contrast(y,p,x,d):
    theta=estimate(x,d,p,y)
    return theta,(x!=0.).sum(0)


def expand(dataset):
    raw=dataset['strength']
    n,m,k=raw.shape
    v=raw.reshape(n,m*k);d=np.repeat(dataset['direction'],k,axis=0)
    return v,d


def learn(t):
    z=state(t,TRAIN);h=recent(t);g=facts(t,TRAIN)
    x,d=expand(g)
    ids=h['episodes'];all_=h['example'];p=z['p'].mean(0)
    y=np.full(len(p),-1,int);y[ids]=h['truth']
    col=np.repeat(g['columns'],len(RULES))
    if not len(col):
        return dict(price=np.zeros(0),uses=np.zeros(0,int),gain=np.zeros((len(all_),0)),
               net=np.zeros((len(all_),0)),hits=np.zeros((len(all_),0),bool),columns=col)
    assert t in informative()and np.all(y[ids]>=0)and np.array_equal(g['ids'],z['ids'])
    price,uses=contrast(y[ids],p[ids],x[ids],d)
    traces=[];savings=[];flips=[]
    for old,now in partitions(z,ids):
        w=estimate(x[old],d,p[old],y[old])
        u=np.arange(len(traces),len(traces)+len(now))
        np.testing.assert_array_equal(all_[u],now)
        traces.extend(now)
        adjustment=w[None,:,None]*x[now,:,None]*d[None]
        initial=h['delta'][np.ix_(u,col)]
        both=project(initial+adjustment)
        both=np.where((x[now]==0.)[...,None],initial,both)
        b,m=evaluate(z,now,both,y)
        savings.append(b-h['brier'][np.ix_(u,col)])
        flips.append(m-h['net'][np.ix_(u,col)])
    np.testing.assert_array_equal(traces,all_)
    gain=np.vstack(savings);flip=np.vstack(flips)
    assert not np.any(np.abs(gain[x[all_]==0.])>EPSILON)
    assert not np.any(flip[x[all_]==0.])
    return dict(price=price,uses=uses,columns=col,gain=gain,net=flip,hits=x[all_]!=0.)


def params():
    return dict(code=sha(Path(__file__)),data=sha(evidence(TRAIN)),earlier=sha(fresh(TRAIN)),
            block=UNIT,seed=SEED,seeds=list(SEEDS),ridge=RIDGE,limit=MAXIMUM,support=ENOUGH,
            sources=[sha(Path(m.__file__))for m in (value_actionloss,value_purchases,value_cuefacts)])


def build():
    cfg=params();tic=monotonic()
    if FROZEN.exists():assert read(FROZEN)['spec']==cfg;return
    files={};stats=[]
    for t in TASKS:
        f=BASE/(t+'.json');a=f.with_suffix('.npz')
        if not f.exists():
            g=learn(t)
            if a.exists():
                with np.load(a,allow_pickle=False)as d:
                    for k,v in g.items():np.testing.assert_array_equal(d[k],v)
            else:save_npz(a,**g)
            publish(f,dict(spec=cfg,hash=sha(a)))
        assert read(f)['spec']==cfg and read(f)['hash']==sha(a)
        files[t]=sha(f)
        with np.load(a,allow_pickle=False)as g:
            for j,m in enumerate(RULES):
                ii=np.arange(j,len(g['price']),len(RULES))
                hits=g['hits'][:,ii].sum(0)
                p=g['price'][ii]
                b=g['gain'][:,ii].sum(0)
                n=g['net'][:,ii].sum(0)
                stats.append(dict(task=t,method=m,questions=len(ii),supported=int((hits>=ENOUGH).sum()),
                  aligned=int((p>EPSILON).sum()),qualify=int(((p>EPSILON)&(b>EPSILON)&
                     (n>=-EPSILON)&(hits>=ENOUGH)).sum()),aggregate_gain=float(b.sum()),aggregate_net=float(n.sum())))
        print(utc(),t,len(stats),round(monotonic()-tic,2),flush=True)
    publish(FROZEN,dict(spec=cfg,files=files,profile=table(FROZEN.with_suffix('.csv'),stats),
              seconds=monotonic()-tic,utc=utc()))


@lru_cache(7)
def record(t):
    f=BASE/(t+'.json');a=f.with_suffix('.npz')
    x=read(FROZEN);assert x['spec']==params()and x['files'][t]==sha(f)and read(f)['hash']==sha(a)
    with np.load(a,allow_pickle=False)as g:return dict(g)


if __name__=='__main__':ArgumentParser().parse_args();build()
