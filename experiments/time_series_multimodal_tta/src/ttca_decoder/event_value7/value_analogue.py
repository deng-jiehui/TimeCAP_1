"""One probabilistic reader for visible measurement tables, with a prior-only twin and exact vintage replacements."""
from value_twins import (SEED,SEEDS,PARTS,TASKS,BASE,OUT,Path,read,sha,digest,publish,np,table,
     posterior,training,batch,source_free,limit,standard,fit,revision,softmax,EPS,MIN,REG,center,basis,
     condition,lru_cache,monotonic,utc,ArgumentParser,save_npz,defaultdict,Counter,metrics,brier)
from value_supplement import (combined,readers,receipt as expanded)
from value_register import QPF,WORDING,REGIONS,SITES,locations,observed,mapfile,short,DAY
from value_widen import ROOT,store
from value_editions import latest
from value_data import SETUP
from value_gambit import phases
from value_trials import strict
from unittest.mock import patch
import value_twins,value_supplement,value_footprint

STUDY=ROOT/'probabilities'
MODES=('alone','analog','context','blind','blend','mean')
TEMPERATURE=1.
BUFFER=8.
PRIOR=2.


def vintage(z,t,i,current):
    """Counterfactual table only. Never present an unavailable day-one issue to a delayed-clock origin."""
    start=int(z['start'][i])
    if z['times'][i]!=start:return
    old1=observed('deferred').get((start,2))
    old2=observed('comparison').get((start,2))
    assert not(old1 and old2)
    previous=old1 or old2
    if not previous:return
    now=observed('daily')[start,1]
    assert tuple(now['validity'])==tuple(previous['validity'])==(start,start+DAY)
    assert 0<previous['ts']<now['ts']==current['time']<start==z['times'][i]
    region,=set(locations(t))&set(REGIONS)
    site=list(SITES).index(REGIONS[region])
    def shown(product):
        return {k:float(short(v))for k,v in zip(WORDING,product['values'][site],strict=True)}
    assert shown(now)==current['fields']
    return shown(previous),previous['ts']


def train(t,stage):
    value_twins.load.cache_clear()
    try:
        with patch.object(value_twins,'directory',combined):
            history=value_twins.histories(t,stage)
    finally:value_twins.load.cache_clear()
    return history


def normalize(a,b):
    mean=a.mean(0)
    v=a.std(0)
    ok=v>1.e-6
    if not np.any(ok):return np.zeros((len(a),0)),np.zeros((len(b),0))
    s=v[ok]*np.sqrt(ok.sum())
    return (a[:,ok]-mean[ok])/s,(b[:,ok]-mean[ok])/s


def predict(p,prior,x,u,y,w):
    """A context-only arm gets identical timestamps, weights, outcomes and base probability features."""
    k=p.shape[-1]
    support=np.bincount(y,weights=w,minlength=k)+1.
    frequency=support/support.sum()
    offset=np.broadcast_to(frequency,p.shape)
    a,b=normalize(basis(p),basis(prior))
    def layer(X,V):
        coeff=fit(X,offset,y,w,PRIOR)
        return softmax(np.log(frequency)+V@coeff,axis=-1)
    solo=layer(x,u)
    shadow=layer(a,b)
    context=layer(np.column_stack([a,x]),np.column_stack([b,u]))
    # Soft empirical reference class defined only by the delivered tables. The kernel is fixed in advance.
    dist=(u*u).sum(1,keepdims=True)+(x*x).sum(1)-2.*u@x.T
    weight=np.exp(-dist.clip(min=0.)/TEMPERATURE)*w[None]
    neighbor=(weight@np.eye(k)[y]+BUFFER*frequency)/(weight.sum(1,keepdims=True)+BUFFER)
    result=dict(alone=solo,analog=neighbor,context=context,blind=shadow,
           blend=(context+solo)*.5,mean=np.broadcast_to(frequency,prior.shape))
    for p_ in result.values():
        assert p_.shape==prior.shape and np.isfinite(p_).all()and np.min(p_)>=0.
        np.testing.assert_allclose(p_.sum(1),1.,atol=EPS)
    return result


def infer(t,stage,sample,label,x):
    z=batch(t,stage)
    pos=source_free(t,stage,BASE)
    keys,p,y,w,uids,ends=zip(*sample)
    assert len(set(uids))>=MIN and max(ends)<pos['times'].min()
    index=combined()['facts']
    train_=[index[k]['fields']for k in keys]
    raw=[index[key]for key in x['ref']]
    at=x['i']
    assert np.array_equal(pos['ids'][at],x['ids'])
    slots=np.searchsorted(z['ix'],pos['ix'][at])
    assert np.array_equal(z['ids'][slots],x['ids'])
    prior=z['p'][:,slots].mean(0)
    current=[d['fields']for d in raw]
    counter=[];when=[]
    for i,d in zip(at,raw):
        earlier=vintage(pos,t,i,d)if label==QPF else None
        u,ts=earlier if earlier else ({},0)
        counter.append(u);when.append(ts)
    result=standard(train_,current+counter)
    if not result:return
    a,b,ok,names=result
    n=len(raw)
    np.testing.assert_array_equal(ok[:n],x['observed'])
    reference=np.concatenate([prior,prior],0)
    views=predict(np.array(p),reference,a,b,np.array(y),np.array(w))
    values={k:np.stack((v[:n],v[n:]),1)for k,v in views.items()}
    labels=np.stack(np.split(ok,2),1)
    receipts=np.column_stack([x['when'],when]).astype('int64')
    assert not np.any(labels&(receipts==0))and (receipts<pos['times'][at,None]).all()
    for name,u in values.items():u[~labels]=0.
    d=dict(**values,received=labels,when=receipts,i=at,ids=x['ids'],ref=x['ref'])
    stats=dict(latest=int(max(ends)),first=int(pos['times'].min()),weight=float(sum(w)),
             fields=names,n=int(labels[:,0].sum()),vintages=int(labels[:,1].sum()),
             references=digest(list(zip(uids,keys))))
    return d,stats


def report(stage):return STUDY/stage/'complete.json'


def recipe(stage):
    return dict(claims=sha(expanded(stage)),base=sha(value_twins.receipt_for(stage)),mode=stage,
             methods=list(MODES),code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),regularization=PRIOR,
             buffer=BUFFER,temperature=TEMPERATURE,inputs=sha(SETUP),vintage=sha(mapfile('comparison')),
             dependencies=[sha(Path(m.__file__))for m in (value_twins,value_supplement,value_footprint)])


def make(stage):
    f=report(stage)
    spec=recipe(stage)
    if f.exists():
        assert read(f)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    tic=monotonic()
    summary={}
    for t in TASKS:
        groups={}
        rows=train(t,stage)
        for label,values in readers(t,stage).items():
            result=infer(t,stage,rows[label],label,values)
            if not result:continue
            d,params=result
            p=f.parent/t/(digest(label)[:16]+'.npz')
            groups[label]=dict(params,table=p.name,sha=store(p,d))
        print(utc(),stage,t,len(groups),'readers',sum(g['vintages']for g in groups.values()),
                  'earlier editions',round(monotonic()-tic,1))
        summary[t]=groups
    publish(f,dict(spec=spec,results=summary,seconds=monotonic()-tic,utc=utc()))


@lru_cache(24)
def bank(t,stage):
    f=report(stage)
    item=read(f)
    assert item['spec']==recipe(stage)
    cases={}
    z=source_free(t,stage,BASE)
    for label,r in item['results'][t].items():
        p=f.parent/t/r['table']
        assert sha(p)==r['sha']and r['latest']<z['times'].min()==r['first']
        with np.load(p,allow_pickle=False)as a:fields=dict(a)
        assert np.array_equal(fields['ids'],z['ids'][fields['i']])
        cases[label]=fields
    return cases


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=PARTS)
    make(parser.parse_args().stage)
