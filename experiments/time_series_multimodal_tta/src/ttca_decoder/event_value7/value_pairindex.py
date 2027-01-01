"""Identical cross-source candidate lists for linguistic and learned automatic queries."""
from value_pairlessons import (SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,ArgumentParser,table,
    utc,monotonic,lru_cache,Counter,defaultdict,save_npz,EARLY,TRAIN,CLOSE,PHASES,FITSTAGES,informative,
    state,OBSERVED,clean,DAY,query,signature,normalize,indices,ENOUGH,MAXIMUM,TOL,EPSILON,REGULARIZATION,
    UNIT,PENALTY,PRIOR,PRIMARY,CLOUD,ROUTES,base,metadata,HOME,TEXT,MEASURE,NOW,DELAYED,DELAYS,catalog,
    FRESH,EDIT,UNION,CLOCK,STALE,TOGETHER,NARROW,CANDIDATES,READERS,OUTPUT,library,stamp,sealed,
    returns,centered,past,LEARN,REQUEST,examples,key,sample,alternatives,preface,account,initial_queries,
    VECTOR,LIST,READY,IDLE,FACT,HIDE,FLIP,PLANS,SYSTEM,LIMIT,REVISION,vectors,verify,write,parse,receipt,
    embed,embeddings)
from value_releasedpairs import features,vectors as heads,receipt as headings,archive,DIM
from value_dailyoffers import bank
from value_contrastfeedback import gradient,ASK,LEARN as DENSE,NEWEST,POOL,take
from value_presspolicy import pricing,correct,multiplier,passage,score,projection,coefficient
from value_purchases import value
from value_backcast import moved
import value_pairlessons,value_releasedpairs,value_presspolicy,value_dailyoffers,value_contrastfeedback

CONDITIONAL='oriented'
PAST='prior'
BLEND='all'
AUTO=(NEWEST,ASK,DENSE,CONDITIONAL)
EXPENSE=(POOL,)


def normalize_rows(x):
    assert np.isfinite(x).all()
    return normalize(x.astype(float))


def release_times(d,docs):
    issued=np.array([docs[j]['time']for j in d['slots']],np.int64)
    previous=np.array([docs[j]['old']for j in d['slots']],np.int64)
    np.testing.assert_array_equal(issued,d['time'])
    assert (issued<d['clocks'][d['pos']]).all()and (previous<issued).all()
    return issued,previous


@lru_cache(10)
def context(t,s,design=NOW):
    d=sealed(t,s,design);z=state(t,s);ix=d['ix'];ptr=d['ptr']
    docs=catalog(t,s,design);pos=d['pos'];count=np.diff(ptr)
    assert np.array_equal(d['ids'],z['ids'][ix])and np.array_equal(d['clocks'],z['times'][ix])
    # In the frozen pulse packet 'old' stores the old-issue reader, not its timestamp.
    # Retrieve both release clocks by their immutable catalog indices.
    issued,previous=release_times(d,docs)
    keys=heads(s);x=features(t,s,design)
    h=np.array([keys[signature(clean(docs[i]['heading']))]for i in d['slots']],np.float32).reshape(-1,DIM)
    # The search service receives the same title, current summary and edit terms for every algorithm.
    # Neither access to 9B readings nor labels is required to form its live index.
    v=normalize_rows(h+x['after'][d['slots']]+x['added'][d['slots']])
    w=np.divide(1.,count,out=np.zeros(len(ix)),where=count>0)
    result=dict(task=t,s=s,z=z,ix=ix,d=d,ptr=ptr,doc=d['slots'],pos=pos,count=count,
             v=v,weight=w[pos],issued=issued,previous=previous,owner=d['slots'])
    if t in informative()and s in FITSTAGES:result['y']=library(t,s,design)['y']
    return result


def order(b,score_):
    assert score_.shape==(len(b['pos']),)and np.isfinite(score_).all()
    x=np.full(len(b['ix']),-1,int)
    for i,(a,c)in enumerate(zip(b['ptr'],b['ptr'][1:])):
        # Already in order of descending time, ascending issuer and immutable entry index.
        if c>a:x[i]=int(a)+np.argmax(score_[a:c])
    return x


def query_results(b,q,lib):
    if q['status']!=READY:return np.full(len(b['ix']),-1,int)
    return order(b,b['v']@lib[signature(query(q['query']))])


def effect(b,view,idx,alpha=None,pool=False):
    z=b['z'];ix=b['ix'];p=z['p'][:,ix]
    assert len(idx)==len(ix)and np.all(idx>=-1)
    seen=idx>=0
    assert np.all(idx[seen]>=b['ptr'][:-1][seen])and np.all(idx[seen]<b['ptr'][1:][seen])
    if pool:
        step=np.zeros_like(p[0])
        np.add.at(step,b['pos'],b['weight'][:,None]*b['d'][view])
    else:step=passage(b['d'][view],idx)
    strength=np.ones(len(ix))if alpha is None else multiplier(p,step,alpha)
    prob=correct(p,step,strength)
    active=np.any(prob!=p,axis=(0,2))
    assert np.all(~active|seen)
    pred=(z['off'][:,ix]+z['slope'][:,ix]*prob).argmax(-1)
    np.testing.assert_array_equal(z['pred'][:,ix[~active]],pred[:,~active])
    g,n=score(b,pred,prob)
    return dict(brier=g,net=n,active=active,seen=seen,index=idx)


def cutoff(t):
    z,paid,y,when=past(t)
    ix=indices(t)[TRAIN]
    mask=np.isin(ix,paid);later=z['times'][ix]>=when
    assert not (mask&later).any()and mask.any()and later.any()
    assert max(z['end'][ix[mask]])<when<=min(z['times'][ix[later]])
    return int(when),mask,later


def aggregate(b,view,mask,category=None):
    d=b['d'];pos=b['pos'];j=b['ix'][pos];z=b['z']
    assert b['s']in FITSTAGES and len(mask)==len(b['ix'])
    valid=mask[pos]&d['served'][pos]
    benefit=returns(z,j,d[view],b['y'][pos])[0]
    if category is not None:
        # A hard automatic challenger can target the same class without producing any language.
        benefit=benefit*(d[view].argmax(1)==category)
    weight=valid*b['weight'];reward=centered(benefit,b['ptr'])
    return (weight*reward)@b['v']


def directions(a,view,category,b=None,keep=None):
    out=[]
    for j in (None,category):
        value_=aggregate(a,view,np.ones(len(a['ix']),bool),j)
        if b is not None:value_+=aggregate(b,view,keep,j)
        out.append(normalize(value_)if np.linalg.norm(value_)>TOL else np.zeros_like(value_))
    return np.asarray(out)


def mechanical(b,vec):
    q=bank()[signature(query(SPEC[b['task']]['question']))]
    return {k:order(b,b['v']@x)for k,x in zip(AUTO,(np.zeros_like(q),q,*vec))}


def total(item,mask):
    assert mask.ndim==1 and len(mask)==len(item['index'])
    g,n,x=(item[k][mask]for k in ('brier','net','active'))
    quote,raw=value(g[:,None],n[:,None],x[:,None],np.ones((1,len(g))))
    return dict(n=len(g),gain=float(g.sum()),net=float(n.sum()),active=int(x.sum()),
         hits=int(item['seen'][mask].sum()),price=float(quote[0,0]),raw=float(raw[0,0]))


def specification(s):
    return dict(pulse=sha(stamp(s,NOW)),vocabulary=sha(headings(s)),embedding=sha(archive(s)),
             script=sha(Path(__file__)),sources=[sha(Path(m.__file__))for m in (value_pairlessons,
                     value_releasedpairs,value_presspolicy,value_contrastfeedback,value_dailyoffers)])
