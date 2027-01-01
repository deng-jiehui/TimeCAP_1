"""Find previously settled decisions by pre-retrieval intent. No current event, future neighbour, or outcome enters a query."""
from value_directory import (SEED,SEEDS,TASKS,OUT,Path,sha,digest,publish,table,read,np,utc,monotonic,
    ArgumentParser,Counter,defaultdict,lru_cache,topics,description,state,save_npz,ROOT,VOCAB,access,flag)
from value_anticipate import current,previous,training,posterior,limit,queries
from value_intent import load as hidden,mark as intents,CHANNELS
from value_semantic import semantic,closing,sqlite3,DB,Vectors,signature,query,embedded
from value_data import data,SPEC
from value_relay import opinions,archive
from value_assimilate import controls
from scipy.spatial.distance import cdist
from scipy.special import softmax
import value_directory,value_intent,value_semantic

AREA=ROOT/'neighbours'
STAGES=('cal','review')
BASIC=('uniform','decision','summary','lexical','clock')
EXPERT=('pre','projection','initial','different','agent','latent','placebo')
TEXT=('target','history','initial','different')
EPS=1.e-10
GOAL='sqrt'


def past(s):return [v for v in previous(s)if v!='early']


def histories(t,s):
    cutoff=limit(t,s)
    h={}
    for part in past(s):
        z,r=access(t,part)
        mask=z['end']<cutoff
        assert np.any(mask)and max(z['end'][mask])<cutoff
        h[part]=np.flatnonzero(mask)
    return h


def distance(x,u):
    assert x.ndim==u.ndim==2 and x.shape[1]==u.shape[1]
    mu=x.mean(0)
    scale=np.mean(np.sum((x-mu)**2,1))
    # All coordinates share one scale per view. No test distribution statistics.
    if scale<EPS:return np.zeros((len(u),len(x)))
    return cdist(u,x,'sqeuclidean')/(2.*scale)


def neighbors(d):
    # Entropy corresponding to sqrt(n) neighbours. Hard ties stay tied, including a constant state.
    assert d.ndim==2 and np.isfinite(d).all()and d.min()>=0
    target=.5*np.log(d.shape[1])
    lo=np.zeros((len(d),1));hi=np.full_like(lo,2.**20)
    gap=d-d.min(1,keepdims=True)
    for _ in range(42):
        mid=(lo+hi)*.5
        w=softmax(-mid*gap,axis=1)
        entropy=-np.sum(w*np.log(w.clip(1e-300)),1,keepdims=True)
        lo=np.where(entropy>target,mid,lo)
        hi=np.where(entropy>target,hi,mid)
    return softmax(-lo*gap,axis=1)


def decision(z):
    p=z['p']
    value=z['off']+z['slope']*p
    x=p.mean(0)
    margin=value.mean(0)
    a,c=current(z)
    eye=np.eye(x.shape[1])
    return np.column_stack([np.sqrt(x.clip(0.,1.)),eye[a],eye[c],
              margin,margin.max(1,keepdims=True)-margin,p.std(0)])


@lru_cache(3)
def words(s):return dict(queries(s))


def summaries(z,s,db):
    out={}
    for k in TEXT:
        points=[words(s)[uid][k]for uid in z['ids']]
        example=next((v for action,v in points if action=='search'),None)
        if example:
            width=len(db[signature(query(example))])
            out[k]=np.stack([db[signature(query(v))]if status=='search'else np.zeros(width)
                                  for status,v in points])
    return out


def states(t,s,db):
    z,_=access(t,s)
    h=hidden(t,s)
    ix=h['ix'].searchsorted(z['ix'])
    np.testing.assert_array_equal(h['ids'][ix],z['ids'])
    a={k:h[k][ix].astype(np.float64)for k in CHANNELS}
    emb=summaries(z,s,db)
    assert set(emb)==set(TEXT)
    a.update(decision=decision(z),summary=emb['history'],clock=controls(z),
           lexical=np.c_[emb['initial'],emb['different']])
    return a,emb


def eligibility(t,docs,db):
    neg=np.stack([db[signature(query(SPEC[u]['question']))]for u in TASKS
                  if SPEC[u]['classes']!=SPEC[t]['classes']])
    cosine=semantic(t,VOCAB)[0]
    test=np.asarray([op['mean']for op in opinions(VOCAB)[t]])
    return dict(semantic=cosine,contrast=cosine-(docs@neg.T).max(1),literacy=test)


def build(t,s,db):
    h=histories(t,s)
    x=defaultdict(list);ids=[];ends=[]
    for part,ix in h.items():
        z,r=access(t,part)
        features,_=states(t,part,db)
        for k,v in features.items():x[k].append(v[ix])
        ids.extend(z['ids'][ix]);ends.extend(z['end'][ix])
    train={k:np.concatenate(v)for k,v in x.items()}
    target,vectors=states(t,s,db)
    z,r=access(t,s)
    assert max(ends)<min(z['times'])and not set(ids)&set(z['ids'])
    assert np.all(np.diff(ends)>=0)
    distances={k:distance(train[k],target[k])for k in train}
    distances['agent']=np.mean([distances[k]for k in ('initial','different')],axis=0)
    distances['latent']=np.mean([distances[k]for k in CHANNELS],axis=0)
    distances['uniform']=np.zeros_like(distances['decision'])
    distances['placebo']=distances['latent'][:,np.random.default_rng(SEED).permutation(len(ids))]
    weights={k:neighbors(d)for k,d in distances.items()}
    assert set(weights)==set(EXPERT+BASIC)
    docs=np.stack([db[signature(query(description(d)))]for d in topics(t,VOCAB)])
    sim={'query_'+k:v@docs.T for k,v in vectors.items()}
    props=eligibility(t,docs,db)
    np.testing.assert_allclose(sim['query_target'],np.broadcast_to(props['semantic'],sim['query_target'].shape),atol=1e-5)
    return dict(ids=z['ids'],historical=np.array(ids),end=np.array(ends),**weights,**sim,**props)


def path(s):return AREA/s/'complete.json'


def parameters(s):
    return dict(seed=SEED,code=sha(Path(__file__)),seeds=list(SEEDS),stage=s,
      goal=GOAL,embeddings=sha(embedded(VOCAB)),ordinal=sha(archive(VOCAB)),
      inputs=[sha(v)for p in (*past(s),s)for v in (flag(p),intents(p))],
      parents=[sha(Path(m.__file__))for m in (value_directory,value_intent,value_semantic)])


def run(s):
    tick=monotonic();cfg=parameters(s)
    mark=path(s)
    if mark.is_file():
        for t in TASKS:weights(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        vec=Vectors(db)
        for t in TASKS:
            dest=mark.parent/(t+'.npz')
            rec=dest.with_suffix('.json')
            if not rec.is_file():
                start=monotonic();r=build(t,s,vec)
                if dest.exists():
                    with np.load(dest,allow_pickle=False)as old:
                        for name,v in r.items():np.testing.assert_array_equal(v,old[name])
                else:save_npz(dest,**r)
                publish(rec,dict(cfg=cfg,data=sha(dest),support=len(r['historical']),until=int(max(r['end'])),
                                 n=len(r['ids']),utc=utc(),seconds=monotonic()-start))
            q=read(rec)
            assert q['cfg']==cfg and q['data']==sha(dest)
            files[t]=sha(rec)
            print(utc(),s,t,q['support'],q['n'],round(monotonic()-tick,2))
    publish(mark,dict(cfg=cfg,files=files,utc=utc(),seconds=monotonic()-tick))


@lru_cache(14)
def weights(t,s):
    meta=read(path(s));rec=path(s).parent/(t+'.json');f=rec.with_suffix('.npz')
    assert meta['cfg']==parameters(s) and meta['files'][t]==sha(rec)and read(rec)['data']==sha(f)
    with np.load(f,allow_pickle=False)as q:r=dict(q)
    z=state(t,s)
    np.testing.assert_array_equal(r['ids'],z['ids'])
    assert max(r['end'])<min(z['times'])
    for k in BASIC+EXPERT:
        np.testing.assert_allclose(r[k].sum(1),1.,atol=1e-10)
    return r


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    run(p.parse_args().stage)
