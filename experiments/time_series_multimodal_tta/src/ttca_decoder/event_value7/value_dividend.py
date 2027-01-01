"""Decompose whole-policy macro F1 and probability loss on settled, time-ordered release interventions."""
from value_kinship import (SEED,SEEDS,TASKS,OUT,Path,sha,digest,publish,table,read,np,utc,monotonic,
    ArgumentParser,Counter,defaultdict,lru_cache,topics,description,state,save_npz,ROOT,VOCAB,access,flag,
    histories,weights,path,BASIC,EXPERT,EPS,STAGES,limit,training)
from value_relay import SOURCES,condition,posterior,MIN
from value_reroute import possible
from value_data import stats
from value_check import brier
from value_rehearse import role
import value_kinship,value_relay,value_reroute

AREA=ROOT/'increments'


def additive(y,before,after,k):
    """after is [seeds, decisions, interventions]. The mean local contrast equals macro F1(after)-macro F1(before)."""
    n=len(y)
    assert before.shape==after.shape[:2]and n==after.shape[1]
    pred=np.eye(k)[before][:,:,None]
    actual=np.eye(k)[y][None,:,None]
    revised=np.eye(k)[after]
    a=(actual+pred).sum(axis=1,keepdims=True)
    b=(actual+revised).sum(axis=1,keepdims=True)
    f=(2.*actual*pred).sum(axis=1,keepdims=True)/np.maximum(1.,a)
    delta=(2.*actual-f)*(revised-pred)/np.maximum(1.,b)
    local=delta.mean(-1)*n
    new=(2.*actual*revised).sum(axis=1,keepdims=True)/np.maximum(1.,b)
    np.testing.assert_allclose(local.mean(1),(new-f).mean(-1)[:,0],rtol=1e-9,atol=1e-12)
    return local


def quadratic(y,p,q):
    """Half-Brier improvement along p + alpha (q - p) equals alpha*linear - alpha**2*cost."""
    delta=q-p[:,:,None]
    true=np.eye(p.shape[-1])[y]
    linear=(delta*(true[None,:,None]-p[:,:,None])).sum(-1)
    cost=.5*np.sum(delta**2,-1)
    actual=.5*np.sum((q-true[None,:,None])**2,-1)
    np.testing.assert_allclose(linear-cost,brier(p,y)[:,:,None]-actual,atol=1e-12)
    return linear,cost


def past(t,s):
    col=defaultdict(list);signals=defaultdict(list);y=[]
    for part,ix in histories(t,s).items():
        z,d=access(t,part)
        y.extend(training(t)[z['ix'][ix]])
        for k in ('p','pred','off','slope'):col[k].append(z[k][:,ix])
        for k in ('ids','ix','end','times'):col[k].append(z[k][ix])
        for k in ('found',*SOURCES):
            signals[k].append(d[k][ix])
    result={k:np.concatenate(a,axis=int(k in ('p','pred','off','slope')))for k,a in col.items()}
    assert np.max(result['end'])<limit(t,s)
    np.testing.assert_array_equal(result['ids'],weights(t,s)['historical'])
    return result,{k:np.concatenate(a)for k,a in signals.items()},np.array(y)


def lift(z,d,y,style):
    x=d[style]
    k=x.shape[-1]
    p=z['p']
    q=condition(p[:,:,None,:],x)
    hard=(z['off'][:,:,None,:]+z['slope'][:,:,None,:]*q).argmax(-1)
    F=additive(y,z['pred'],hard,k)
    L,C=quadratic(y,p,q)
    shared=np.any(q!=p[:,:,None,:],axis=(0,-1))
    assert np.all(~shared|d['found'])
    np.testing.assert_array_equal(F.mean(0)[~shared],0.)
    a=(z['off']+z['slope']*p).mean(0)
    i,j=np.argsort(-a,axis=1,kind='stable')[:,:2].T
    ix=np.arange(len(y))
    sign=np.sign(x[ix,:,i]-x[ix,:,j])
    return dict(credit=F.mean(0),linear=L.mean(0),variance=C.mean(0),used=shared,sign=sign,
             flips=(hard!=z['pred'][:,:,None]).mean(0))


def info(t,s):
    z,d,y=past(t,s)
    fresh,_=access(t,s)
    k=z['p'].shape[-1]
    a={}
    for name in SOURCES:a[name]=lift(z,d,y,name)
    arrays={key:np.stack([x[key]for x in a.values()])for key in next(iter(a.values()))}
    good=np.any(arrays['used'],axis=1)
    g=d['found'].sum(0)
    available=(g>=MIN)&good[0]&(len(np.unique(y))==k)
    could=np.column_stack([possible(fresh,d['domestic'][:,j]) for j in range(len(g))])
    name_matrix=np.array([r['key']for r in topics(t,VOCAB)])
    assert name_matrix.shape[0]==len(g)
    ledger=[]
    for j,key in enumerate(name_matrix):
        for c,version in enumerate(SOURCES):
            ledger.append(dict(task=t,source=j,issuer=key[1],family=key[0],kind=version,n=len(y),
                   seen=int(g[j]),allowed=bool(available[j]),f=float(np.mean(arrays['credit'][c,:,j])),
                   brier=float(np.sum(arrays['linear'][c,:,j]-arrays['variance'][c,:,j])),
                   flips=float(np.sum(arrays['flips'][c,:,j])),reachable=int(could[:,j].sum())))
    return dict(archive=name_matrix,past=z['ids'],ids=fresh['ids'],possible=could,valid=available,
              used_view=good,published=d['found'],**arrays),ledger


def settings(s):
    return dict(dependency=sha(path(s)),program=sha(Path(__file__)),phase=s,minimum=MIN,
          inputs=[sha(Path(m.__file__))for m in (value_kinship,value_relay,value_reroute)],
          sources=list(SOURCES),seeds=list(SEEDS),seed=SEED)


def mark(s):return AREA/s/'complete.json'


def run(s):
    tick=monotonic();cfg=settings(s);p=mark(s)
    if p.is_file():
        for t in TASKS:outcomes(t,s)
        return
    files={};board=[]
    assert not (OUT/'frozen.json').exists()
    for t in TASKS:
        f=p.parent/(t+'.npz')
        record=f.with_suffix('.json')
        if not record.exists():
            start=monotonic();r,ledger=info(t,s)
            if f.exists():
                with np.load(f,allow_pickle=False)as old:
                    for key,v in r.items():np.testing.assert_array_equal(old[key],v)
            else:save_npz(f,**r)
            publish(record,dict(spec=cfg,sha=sha(f),ledger=ledger,utc=utc(),seconds=monotonic()-start))
        d=read(record)
        assert d['spec']==cfg and d['sha']==sha(f)
        files[t]=sha(record);board.extend(d['ledger'])
        print(utc(),s,t,len(d['ledger']),round(monotonic()-tick,2))
    publish(p,dict(spec=cfg,files=files,table=table(p.with_suffix('.csv'),board),
           utc=utc(),seconds=monotonic()-tick))


@lru_cache(14)
def outcomes(t,s):
    m=mark(s);p=m.parent/(t+'.npz')
    meta=read(m);f=p.with_suffix('.json')
    assert settings(s)==meta['spec'] and sha(f)==meta['files'][t]and sha(p)==read(f)['sha']
    with np.load(p,allow_pickle=False)as r:return dict(r)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    run(p.parse_args().stage)
