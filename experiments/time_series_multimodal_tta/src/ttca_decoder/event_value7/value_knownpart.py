"""Can the external reading be inferred from the inputs of the fixed routine forecaster?"""
from value_data import (OUT,TASKS,SEED,SEEDS,SETUP,sha,Path,read,publish,table,monotonic,utc,np,
       ArgumentParser,lru_cache,digest,data)
from value_trials import freeze,review_calibration,mark as snapshot,pick,result,validate,strict
from value_assimilate import state,normal,fit_step,RIDGE
from value_firmness import origin,PRIMARY,PRIOR
from value_actionloss import (TRAIN,CLOSE,PHASES,EPSILON,UNIT,MAXIMUM,control,partitions,
        REGULARIZATION,ZOOM,infer,evaluate)
from value_purchases import (plans as price,post_value)
from value_contentscope import (TRAINED,context,truncate,exposure,FREE,EVEN,acquired,delivery)
from value_lexprice import ledger
from value_again import initial
from value_switchreader import AGENTS,check
from value_backcast import absent
import value_livepair,value_contentscope,value_lexprice,value_actionloss,value_assimilate,value_again,value_purchases
from itertools import chain

DIARY=OUT/'diagnosis'/'knownpart'
STORAGE=DIARY/TRAIN/'logged.json'
RAW='issued'
KNOWN='virtual'
NEW='unexpected'
FIT='innovation'
REBUILT='refitted'
BLOCKS=(RAW,KNOWN,NEW,FIT,REBUILT)
AT_TIME='virtual_hit'
PREDICTED='simulation'
ARCHIVE='past'
MATCH='concurrent'
CALIBRATED='field'
COST_FREE=(KNOWN,PREDICTED)
MODELS=(*BLOCKS,AT_TIME,PREDICTED)
TOL=1.e-10


@lru_cache(21)
def routine(t,s):
    z=state(t,s)
    arr=initial(t)['pair'][0]
    full=data(t)
    v=z['ix']
    np.testing.assert_array_equal(full['ids'][v],z['ids'])
    np.testing.assert_array_equal(full['times'][v],z['times'])
    assert not (full['observed'][v]>z['times'][:,None]).any()
    return arr[v]


def field_basis(p,u,x,y):
    # Equalize total column scale across feeds of different widths. No parameters from later dates.
    a,ok=normal(x,y)
    if not ok[:len(p)].any():return np.zeros((len(a),0))
    kept=ok[:len(p)].any(0)
    return control(p,u,a[:,kept],ok[:,kept])/np.sqrt(kept.sum())


def expected(p,u,raw,usable,columns):
    n=len(p);d=columns.shape[-1]
    assert len(raw)==len(columns)==n+len(u)
    if not d or not raw.shape[1]:return np.zeros_like(raw)
    # Estimate separately on the dates with a measurable signal; no zero imputation for a missing release.
    mask=usable[:n].astype(float);f=columns[:n]
    ss=(mask.T@((f[:,:,None]*f[:,None,:]).reshape(n,-1))).reshape(-1,d,d)
    cross=(mask*raw[:n]).T@f
    beta=np.linalg.solve(ss+REGULARIZATION*np.eye(d)[None],cross[...,None])[...,0]
    return np.clip(columns@beta.T,-ZOOM,ZOOM)


def limit(x):
    return x/np.maximum(1.,np.abs(x).max(-1,keepdims=True)/MAXIMUM)


def propose(p,target,old,background,u,docs,now,check_raw=False):
    m=len(p)
    assert len(old)==len(background)==len(target)==m
    assert len(docs)==len(now)==len(u)and docs.shape[1]==old.shape[1]
    if not old.shape[1]:
        return {k:np.zeros((*docs.shape,u.shape[-1]))for k in MODELS},np.zeros_like(docs,bool),{}
    x,active=normal(old,docs)
    raw=control(p,u,x,active)
    shape=field_basis(p,u,background,now)
    guess=expected(p,u,raw,active,shape)
    known=np.where(active,guess,0.)
    residue=raw-known
    np.testing.assert_allclose(raw,known+residue,atol=1.e-12)
    direct=fit_step(p,raw[:m],target);novel=fit_step(p,residue[:m],target)
    virtual=fit_step(p,guess[:m],target)
    def multiply(x,b):return x[m:,:,None]*b[None]
    a=multiply(raw,direct);b=multiply(guess,direct);r=multiply(residue,direct)
    q=multiply(residue,novel);h=multiply(known,direct)
    np.testing.assert_allclose(a,h+r,atol=1.e-12)
    out={RAW:a,KNOWN:b,AT_TIME:h,NEW:r,FIT:q,REBUILT:h+q,PREDICTED:multiply(guess,virtual)}
    out={k:limit(v)for k,v in out.items()}
    seen=active[m:]
    if check_raw:
        native,ok=infer(p,target,old,u,docs)
        np.testing.assert_array_equal(ok,seen)
        np.testing.assert_allclose(native,out[RAW],atol=1.e-12,rtol=1.e-12)
    for k,v in out.items():
        assert np.isfinite(v).all()
        if k not in COST_FREE:assert not (v[~seen]!=0.).any()
    return out,seen,dict(signal=raw[m:],expected=guess[m:],unexpected=residue[m:])


def roll(t):
    z=state(t,TRAIN);h=ledger(t)
    seq=h['episodes'];x=h['readings'];y=h['truth'];p=h['pre']
    np.testing.assert_array_equal(seq,np.arange(len(seq)))
    a=routine(t,TRAIN)[seq]
    np.testing.assert_allclose(z['p'][:,seq].mean(0),p)
    assert max(z['end'][seq])<min(state(t,CLOSE)['times'])
    log=[];checks=[]
    for prefix,ix in partitions(z,seq):
        assert max(z['end'][prefix])<min(z['times'][ix])
        g,live,terms=propose(p[prefix],y[prefix],x[prefix],a[prefix],p[ix],x[ix],a[ix],True)
        episode=dict(example=ix,seen=live)
        if terms:episode.update(terms)
        for k,delta in g.items():
            if x.shape[1]:loss,net=evaluate(z,ix,delta,y)
            else:loss=net=np.zeros(live.shape)
            episode.update({k+'_delta':delta,k+'_brier':loss,k+'_net':net})
        log.append(episode)
        checks.append(dict(first=int(min(z['times'][ix])),through=int(max(z['end'][prefix])),
               n=len(ix),prior=len(prefix)))
    records={k:np.concatenate([r[k]for r in log])for k in log[0]}
    np.testing.assert_array_equal(records['example'],h['example'])
    np.testing.assert_array_equal(records['seen'],h['active'])
    for v in ('brier','net','delta'):
        np.testing.assert_allclose(records[RAW+'_'+v],h[v],atol=1.e-12,rtol=1.e-12)
    return records,checks


def settings():
    return dict(version=sha(Path(__file__)),seeds=list(SEEDS),seed=SEED,setup=sha(SETUP),source=sha(TRAINED),
          history=UNIT,ridge=RIDGE,projection=REGULARIZATION,clamp=MAXIMUM,blocks=list(MODELS),
          code=[sha(Path(m.__file__))for m in (value_lexprice,value_actionloss,
            value_assimilate,value_again,value_purchases)])


def train():
    tic=monotonic();cfg=settings();f=STORAGE
    if f.exists():assert read(f)['spec']==cfg;return
    files={}
    for t in TASKS:
        p=f.parent/(t+'.json');a=p.with_suffix('.npz')
        if not p.exists():
            arrays,checks=roll(t)
            from value_data import save_npz
            if a.exists():
                with np.load(a,allow_pickle=False)as earlier:
                    for k,v in arrays.items():np.testing.assert_array_equal(earlier[k],v)
            else:save_npz(a,**arrays)
            publish(p,dict(config=cfg,dates=checks,file=sha(a)))
        assert read(p)['config']==cfg and read(p)['file']==sha(a)
        files[t]=sha(p)
        print(t,len(read(p)['dates']),flush=True)
    publish(f,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def readback(t):
    f=STORAGE.parent/(t+'.json');p=f.with_suffix('.npz');r=read(STORAGE)
    assert r['spec']==settings()and r['files'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as source:return dict(source)


def feedback(t,h,policy):
    f=readback(t)
    np.testing.assert_array_equal(f['example'],h['example'])
    return h|{k:f[policy+'_'+k]for k in ('brier','net','delta')}


if __name__=='__main__':
    ArgumentParser().parse_args();train()
