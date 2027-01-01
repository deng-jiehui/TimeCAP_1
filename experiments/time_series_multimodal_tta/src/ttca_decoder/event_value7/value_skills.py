"""Price the answer, not the topic name. Freeze response models one period before estimating search value."""
from value_channels import (TASKS,OUT,BASE,CODES,ALERT,TERM,GUIDANCE,WEATHER,QUOTE,PUBLIC,SPEC,SEED,SEEDS,
    data,SETUP,shelf,np,Counter,defaultdict,digest,publish,save_npz,sha,read,utc,Path,ArgumentParser,
    lru_cache,monotonic,DAY,table)
from value_assimilate import state,previous,limit,training,posterior,stats,vote
from value_check import metrics,brier
from value_panel import marker
from scipy.optimize import minimize
from scipy.special import ndtri,softmax,log_softmax
from scipy.stats import rankdata
import value_channels,value_assimilate,value_last
import warnings

ROOT=OUT/'discovery/response'
PHASES=('fit','cal','review')
MIN=24
REG=16.
BOUND=2.
READINGS=('answer','prior','conditional','orthogonal')
SYSTEMS=('same','exchange')
EPS=1.e-8


def logits(p):
    u=np.log(np.maximum(EPS,p))
    return u-u.mean(-1,keepdims=True)


def slope(x,y,prior,weight,l2):
    k=prior.shape[1]
    labels=np.eye(k)[y]
    offset=logits(prior)
    def obj(flat):
        b=flat.reshape(x.shape[-1],k)
        z=x@b+offset
        loss=-np.sum(weight*log_softmax(z,axis=1)[np.arange(len(y)),y])+.5*l2*flat.dot(flat)
        gradient=(x.T@(weight[:,None]*(softmax(z,axis=1)-labels))).ravel()+l2*flat
        return loss,gradient
    res=minimize(obj,np.zeros(x.shape[-1]*k),method='L-BFGS-B',jac=True,options=dict(maxiter=200))
    if not res.success and np.abs(res.jac).max()>1.e-4:raise RuntimeError(str(res.message))
    return res.x.reshape(-1,k)


def normalize(h,u):
    n=len(h)
    values=np.concatenate((h,u))
    features=[]
    for raw in values.T:
        valid=np.isfinite(raw)
        training_values=raw[:n][valid[:n]]
        if len(training_values)<MIN//2 or np.ptp(training_values)<EPS:continue
        a=np.sort(training_values)
        x=raw[valid]
        rank=(a.searchsorted(x,'left')+a.searchsorted(x,'right'))*.5
        q=ndtri((rank+.5)/(len(a)+1.)).clip(-2.,2.)
        q=q-q[:len(a)].mean()
        s=q[:len(a)].std()
        z=np.zeros(len(raw))
        z[valid]=q/max(.5,s)
        features.append(z)
    out=np.column_stack(features)if features else np.zeros((len(values),0))
    return out[:n],out[n:]


def adjust(log_ratio):
    # An upper bound on the largest change in pairwise log odds.
    a=log_ratio-log_ratio.mean(-1,keepdims=True)
    return a*np.minimum(1.,BOUND/np.maximum(EPS,np.ptp(a,axis=-1,keepdims=True)))


def messages(train,test):
    p=train['p'];y=train['y'];w=train['w']
    x,u=normalize(train['x'],test['x'])
    out={r:np.zeros_like(test['p']) for r in READINGS}
    if x.shape[1]==0 or np.unique(y).size<2:return out
    raw=w@np.eye(p.shape[-1])[y]+1.
    freq=np.broadcast_to(raw/raw.sum(),p.shape)
    # A stand-alone retrieval, and its contribution relative to unconditional class rates.
    direction=u@slope(x,y,freq,w,REG)
    out['prior']=adjust(direction)
    out['answer']=adjust(direction+logits(freq[:1])-logits(test['p']))
    # Same linear model with issued probabilities as fixed offsets. No intercept is added to either update.
    beta=slope(x,y,p,w,REG)
    out['conditional']=adjust(u@beta)
    # Subtract what the original forecast already explains. Missing fields have zero contrast.
    def basis(p):return np.column_stack((np.ones(len(p)),p,p**2))
    a,b=basis(p),basis(test['p'])
    reg=np.diag([0.]+[1.]*(a.shape[1]-1))
    center=np.linalg.solve(a.T@(w[:,None]*a)+reg,a.T@(w[:,None]*x))
    residual=x-a@center
    out['orthogonal']=adjust((u-b@center)@slope(residual,y,p,w,REG))
    return out


def related(key,other):
    if key[0]!=other[0]:return False
    return key[0]in (GUIDANCE,WEATHER,ALERT)or key==other


@lru_cache(42)
def prefix_records(t,s,cut):
    results=[]
    y=training(t)
    for prior in previous(s):
        z=state(t,prior)
        valid=z['end']<cut
        if not valid.any():continue
        j=z['ix'][valid]
        assert z['end'][valid].max()<cut
        results.append(dict(ix=j,p=z['p'][:,valid].mean(0),y=y[j],ids=z['ids'][valid],
                            end=z['end'][valid],times=z['times'][valid]))
    if not results:return
    r={k:np.concatenate([d[k]for d in results])for k in results[0]}
    assert np.all(np.diff(r['ix'])>0)
    return r


def examples(t,s,key,system):
    cut=limit(t,s)
    sources=[]
    for other in TASKS:
        if SPEC[t]['classes']!=SPEC[other]['classes']:continue
        if other!=t and system=='same':continue
        prompt=prefix_records(other,s,cut)
        if prompt is None:continue
        rows=[]
        seen=set()
        for peer,q in shelf(other).items():
            if peer!=key and system=='same':continue
            if not related(key,peer):continue
            np.testing.assert_array_equal(q['terms'],shelf(t)[key]['terms'])
            keep=[]
            for i,j in enumerate(prompt['ix']):
                k=q['ref'][j]
                if not k or k in seen or not np.isfinite(q['x'][j]).any():continue
                assert q['time'][j]<prompt['times'][i]<cut
                keep.append(i);seen.add(k)
            if not keep:continue
            m=prompt['ix'][keep]
            rows.append(dict(pos=np.array(keep),x=q['x'][m],ref=q['ref'][m]))
        if rows:
            pos=np.concatenate([u['pos']for u in rows])
            # Multiple station reports for a forecast do not multiply the outcome weight.
            sources.append(dict(w=1./np.bincount(pos)[pos],x=np.concatenate([u['x']for u in rows]),
                ref=np.concatenate([u['ref']for u in rows]),
                **{k:prompt[k][pos]for k in ('p','y','ids','end')}))
    if not sources:return
    return {k:np.concatenate([d[k]for d in sources])for k in sources[0]}


def respond(t,s,key):
    z=state(t,s);q=shelf(t)[key];j=z['ix']
    reports=q['ref'][j]
    receipt=(reports!='') & np.isfinite(q['x'][j]).any(1)
    keys=np.unique(reports[receipt])
    query=dict(x=q['x'][j[receipt]],p=z['p'][:,receipt].mean(0))
    n=len(receipt);k=z['p'].shape[-1]
    outputs=np.zeros((len(SYSTEMS),len(READINGS),n,k));log=[]
    cache={}
    for i,system in enumerate(SYSTEMS):
        a=examples(t,s,key,system)
        meta=dict(system=system,n=0,rows=0,last=0,independent=0,valid=0)
        if a is not None:
            assert not set(a['ids'])&set(z['ids'])
            assert max(a['end'])<z['times'].min()
            pool=digest(list(zip(a['ids'].tolist(),a['ref'].tolist())))
            meta.update(n=round(a['w'].sum()),rows=len(a['w']),last=int(a['end'].max()),
                        independent=len(set(a['ref'])),signature=pool)
            if min(meta['n'],meta['independent'])>=MIN and np.unique(a['y']).size>1:
                ok=receipt&~np.isin(reports,a['ref'])
                meta.update(valid=int(ok.sum()))
                if ok.any():
                    if pool not in cache:
                        msg=messages(a,query)
                        cache[pool]=np.stack([msg[c]for c in READINGS])
                    outputs[i][:,ok]=cache[pool][:,ok[receipt]]
        log.append(meta)
    assert np.isfinite(outputs).all()
    assert (np.ptp(outputs,axis=-1)<=BOUND+EPS).all()
    return outputs,log,receipt


def config(s):
    return dict(projection=sha(BASE/'complete.json'),original=sha(marker('cal'if s=='fit'else s)),
                software=[sha(Path(m.__file__))for m in (value_channels,value_assimilate,value_last)]+[sha(Path(__file__))],
                seed=SEED,seeds=list(SEEDS),stage=s,min=MIN,reg=REG,cap=BOUND,version=list(READINGS),modes=list(SYSTEMS))


def flag(s):return ROOT/s/'complete.json'


def run(s):
    begin=monotonic();path=flag(s);cfg=config(s)
    if path.exists():
        assert read(path)['spec']==cfg
        for t in TASKS:payload(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={};edges=[]
    for t in TASKS:
        z=state(t,s)
        values=[];ok=[];rows=[]
        for pos,key in enumerate(shelf(t)):
            a,desc,received=respond(t,s,key)
            values.append(a);ok.append(received)
            for item in desc:
                rows.append(dict(task=t,i=pos,group=key[0],issuer=key[1],receipt=int(received.sum()),
                                 **dict(dict(signature=''),**item)))
        edges+=rows
        info=dict(ids=z['ids'],ix=z['ix'],keys=list(shelf(t)),reports=np.array(ok),effect=np.array(values))
        dest=path.parent/(t+'.npz')
        if dest.exists():
            with np.load(dest,allow_pickle=False)as f:
                for k,v in info.items():np.testing.assert_array_equal(f[k],v)
        else:save_npz(dest,**info)
        files[t]=sha(dest)
        print(utc(),t,np.array(values).shape,round(monotonic()-begin,1))
    publish(path,dict(spec=cfg,files=files,meta=table(path.parent/'training.csv',edges),
            utc=utc(),seconds=monotonic()-begin))


@lru_cache(21)
def payload(t,s):
    path=flag(s);meta=read(path)
    dest=path.parent/(t+'.npz')
    assert meta['spec']==config(s)and sha(dest)==meta['files'][t]
    with np.load(dest,allow_pickle=False)as f:r=dict(f)
    z=state(t,s)
    for k in ('ids','ix'):np.testing.assert_array_equal(r[k],z[k])
    np.testing.assert_array_equal(r['keys'],list(shelf(t)))
    return r


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',nargs='+',choices=PHASES)
    a=p.parse_args()
    for s in a.stage:run(s)
