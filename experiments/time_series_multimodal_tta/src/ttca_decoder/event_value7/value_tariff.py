"""Offline rewards of a whole check against the unchanged forecast. Freeze prices before dispatch."""
from value_assimilate import (BASE,INDEX,GENERATORS,METHODS,SCHEMAS,material,OUT,Path,TASKS,SPEC,SEED,SEEDS,
       read,sha,digest,utc,monotonic,publish,table,Counter,np,ArgumentParser,lru_cache,defaultdict,
       MIN,EPS,store,posterior,condition,mark,reading,training,stats,vote,limit,DEVELOP,READERS)
from value_lessons import phases
from value_blocknull import metrics
import value_assimilate,value_blocknull

PRICE=BASE/'reward'
MECHANISMS=(('residual',1.),('direction',1.),('standalone',.5),('standalone',1.))
MAX_COLUMNS=256


def predictions(p,value,active,reader,rate):
    # Accept exactly one reading per request. No mixing across report addresses.
    old=p[:,:,None,:]
    if reader in ('residual','direction'):
        prob=condition(old,np.where(active[:,:,None],value,0.),float(rate))
    elif reader=='standalone':prob=np.where(active[None,:,:,None],old*(1.-rate)+value[None]*rate,old)
    else:raise KeyError(reader)
    return prob


def perf(y,pred,q):
    # axes [seed, event, proposal, class]
    return metrics(y,pred.transpose(2,0,1),q.transpose(2,0,1,3))


def advantages(z,y,q):
    p=z['p']
    old=z['pred']
    k=p.shape[-1]
    a=(z['off'][:,:,None]+z['slope'][:,:,None]*q).argmax(-1)
    ref=perf(y,old[:,:,None],p[:,:,None])
    v=perf(y,a,q)-ref
    labels=np.eye(k)[y]
    proper=.5*np.mean(np.sum((labels-p)**2,axis=-1)[:,:,None]-
                         ((labels[:,None]-q)**2).sum(-1),axis=0)
    move=(a!=old[:,:,None]).any(0)
    np.testing.assert_allclose(v[:,2],-proper.mean(0),atol=1.e-8)
    majority=(np.eye(k)[a].sum(axis=0)+.1*np.eye(k)[a[0]]).argmax(-1)
    prev=vote(old,k)==y
    hit=majority==y[:,None]
    std=np.sqrt(np.sum((proper-proper.mean(0))**2,axis=0))
    return dict(f1=v[:,0],accuracy=v[:,1],ba=v[:,4],kappa=v[:,3],proper=proper.sum(0),sd=std,
          fixed=(hit&~prev[:,None]).sum(0),hurt=(~hit&prev[:,None]).sum(0),moved=move.sum(0),
          length=np.full(v.shape[0],len(y)))


def survey(t,period,s):
    z,bank,h=reading(t,period)
    keep=z['end']<limit(t,s)
    assert z['end'][keep].max()<limit(t,s)
    truth=training(t)[z['ix'][keep]]
    fields={k:z[k][:,keep]for k in ('p','pred','off','slope')}
    random=np.random.default_rng(SEED).permutation(truth)
    n=len(h['supported'])
    results={}
    for j,(reader,rate)in enumerate(MECHANISMS):
        out=defaultdict(list)
        for pos in range(0,n,MAX_COLUMNS):
            cols=slice(pos,pos+MAX_COLUMNS)
            active=h['observed'][keep,cols]
            v=h[reader][keep,cols]
            q=predictions(fields['p'],v,active,reader,rate)
            for kind,y in [('live',truth),('noise',random)]:
                d=advantages(fields,y,q)
                for name,w in d.items():out[kind+'_'+name].append(w)
            out['support'].append(active.sum(0))
        for name,x in out.items():results.setdefault(name,[]).append(np.concatenate(x))
    return {k:np.stack(v,axis=1)for k,v in results.items()}


def tag(t,s):return PRICE/s/(t+'.json')


def spec(t,s):
    return dict(task=t,seed=SEED,training=list(phases(s)),cut=limit(t,s),
          readers=[list(q)for q in MECHANISMS],code=sha(Path(__file__)),
          dependencies=[sha(Path(m.__file__))for m in (value_assimilate,value_blocknull)],
          history=[sha(mark(t,r))for r in phases(s)],dictionary=sha(INDEX))


def commit(t,s):
    tic=monotonic()
    note=tag(t,s);f=note.with_suffix('.npz')
    cfg=spec(t,s)
    if not note.exists():
        assert not (OUT/'frozen.json').exists()
        a=[survey(t,r,s)for r in phases(s)]
        payload={k:np.stack([b[k] for b in a])for k in a[0]}
        count=(payload['live_f1']>0)&(payload['live_proper']>0)
        eligible=(count&(payload['support']>=MIN)).all(0)
        m=material(t)
        rows=[]
        for i,j in np.argwhere(eligible):
            info=m['terms'][i]
            source=m['keys'][info['key']]
            def take(k):return float(payload['live_'+k][:,i,j].sum())
            rows.append(dict(task=t,source=source[1],group=source[0],question=info['text'],issuer=' '.join(info['types']),
                reader=MECHANISMS[j][0],rate=MECHANISMS[j][1],f1=take('f1')/len(a),proper=take('proper'),
                saved=take('fixed'),harm=take('hurt'),noise=take('sd')))
        summary=table(note.with_suffix('.csv'),rows)if rows else None
        publish(note,dict(spec=cfg,sha=store(f,payload),summary=summary,eligible=int(eligible.sum()),
           n=len(m['terms'])*len(MECHANISMS),utc=utc(),seconds=monotonic()-tic))
    r=read(note)
    assert r['spec']==cfg and sha(f)==r['sha']
    print(utc(),t,r['eligible'],r['n'],round(r['seconds'],1))


@lru_cache(14)
def past(t,s):
    note=tag(t,s);f=note.with_suffix('.npz')
    a=read(note)
    assert a['spec']==spec(t,s)and sha(f)==a['sha']
    with np.load(f,allow_pickle=False)as b:return dict(b)


def values(t,s,which='proper',source='live'):
    d=past(t,s)
    v={k.split('_',1)[1]:a for k,a in d.items()if k.startswith(source+'_')}
    active=d['support']>=MIN
    stable=(v['f1']>EPS)&(v['proper']>EPS)
    gain=v['proper']/v['length']
    if which=='proper':val=gain
    elif which=='f1':val=v['f1']
    elif which=='all':val=gain;stable=active
    elif which=='bound':val=(v['proper']-v['sd'])/v['length']
    elif which=='fixes':val=(v['fixed']-v['hurt'])/v['length']
    elif which=='mix':val=(v['f1']+gain+v['accuracy'])/3.
    elif which=='repay':val=gain;stable&=v['fixed']>=v['hurt']
    else:raise KeyError(which)
    return np.min(np.where(stable&active,val,-np.inf),axis=0)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEVELOP)
    s=p.parse_args().stage
    for t in TASKS:commit(t,s)
