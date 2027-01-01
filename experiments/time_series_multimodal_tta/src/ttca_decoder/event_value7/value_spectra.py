"""Separate the measured surprise from the part predictable from regular evidence.

Retain every candidate field. A later policy may ask for an arbitrary description of one of them.
One forecast origin (not one timetick) has unit training weight.
"""
from value_cardsheet import (SHELF,MARK,SEED,SEEDS,DAY,AREA,MIN,TASKS,STAGES,Path,OUT,read,utc,
       publish,save_npz,table,sha,digest,np,lru_cache,ArgumentParser,monotonic,history,limit,controls,
       state,training,posterior,load as sheets,select,data,WORDS,frequency,CONTRACT,defaultdict,Counter)
from value_data import SPEC,vote,stats
from value_assimilate import normal
from value_anticipate import center
from value_last import receipt
from value_skills import slope,BOUND,adjust
from value_wavegain import bound,EPS,eligible,current,reach,settle,previous,role,moved,brier
import value_skills,value_anticipate,value_last,value_cardsheet,value_wavegain,value_assimilate
import warnings

ROOT=AREA/'surprises'
METHODS=('surprise','reported','expected','pattern')
MOMENTS=('level','low','high','dispersion','last','contrast','deviation','burst')
L2=8.
MAXSTD=3.


def shape(x):
    # Position and order are relative to the report, not to the dataset.
    n,w,p=x.shape
    if w==1:return x[:,0,None,:]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        mu=np.nanmean(x,axis=1)
        low=np.nanmin(x,axis=1);high=np.nanmax(x,axis=1)
        sigma=np.nanstd(x,axis=1)
        half=w//2;last=np.nanmean(x[:,-max(1,w//4):],axis=1)
        change=np.nanmean(x[:,half:],axis=1)-np.nanmean(x[:,:half],axis=1)
        dev=np.nanmean(np.abs(x),axis=1)
        burst=np.nanmax(np.abs(np.diff(x,axis=1)),axis=1)
    return np.stack([mu,low,high,sigma,last,change,dev,burst],axis=1)


def encode(h,z,m):
    n=len(h['ids'])
    flat=m.reshape(len(m),-1)
    v,ok=normal(flat[:n],flat[n:])
    corrected=center(v,h['context'],controls(z),ok)
    # At the field level, missing values are neutral before and after adjusting for context.
    assert not v[~ok].any()and not corrected[~ok].any()
    expect=np.where(ok,(v-corrected).clip(-MAXSTD,MAXSTD),0.)
    return tuple(x.reshape(m.shape)for x in (v,corrected,expect,ok))


def unique(x,mask):
    # Remove exact duplicates (e.g. |x| == x for positive measurements) using training rows only.
    a=np.where(mask,x,-100.)
    _,idx=np.unique(a,axis=1,return_index=True)
    idx=np.sort(idx)
    return idx[mask[:,idx].sum(0)>=MIN]


def learn(x,p,y,valid):
    scale=np.sqrt(np.mean(np.sum(x[valid]**2,axis=1)))if np.any(valid)else 0.
    if scale<EPS or len(np.unique(y[valid]))<2 or valid.sum()<MIN:return None
    return slope(x[valid]/scale,y[valid],p[valid],np.ones(valid.sum()),L2)/scale


def contrast(xini,xact,xmean,mask,h,include):
    n=len(h['p']); k=h['p'].shape[-1]
    def flat(x):return x[:,:,include].reshape(len(x),-1)
    raw,active,expected,ok=map(flat,(xini,xact,xmean,mask))
    cols=unique(raw[:n],ok[:n])
    valid=ok[:,cols].any(1)
    y=h['y'];p=h['p']
    before,after,ex=raw[:,cols],active[:,cols],expected[:,cols]
    null=np.zeros((len(METHODS),len(after)-n,k))
    if not len(cols):return null,valid[n:]
    for i,x in enumerate([after,before,after]):
        fit=learn(x[:n],p,y,valid[:n])
        if fit is None:continue
        null[i]=bound((x[n:]if i!=2 else ex[n:])@fit)
    # Give the largest genuinely surprising movement in the issue its own direction.
    dif=(after*np.abs(after))
    beta=learn(dif[:n],p,y,valid[:n])
    if beta is not None:null[-1]=bound(dif[n:]@beta)
    null[:,~valid[n:]]=0.
    return null,valid[n:]


def compile_issue(h,z,d):
    ordered=np.r_[h['ix'],z['ix']]
    n=len(h['ix'])
    x=d['x'][ordered]
    times=d['time'][ordered];obs=times>0
    assert np.all(times<np.r_[h['times'],z['times']])and not np.isfinite(x[~obs]).any()
    dims=x.shape[-1]
    m=shape(x)
    raw,active,expected,ok=encode(h,z,m)
    choices=[np.ones(dims,bool),*np.eye(dims,dtype=bool)]
    bank=[contrast(raw,active,expected,ok,h,w)for w in choices]
    delta=np.stack([v[0]for v in bank],2)
    seen=np.stack([v[1]for v in bank],1)
    assert not seen[~obs[n:]].any()
    assert np.isfinite(delta).all()and not np.any(delta[:,~seen])
    amplitude=np.where(ok[n:],np.abs(active[n:]),0.)
    # The following quantities are for the search index, not for pre-search decisions.
    mag=np.max(amplitude,axis=1)
    sub=np.argmax(amplitude,axis=1)
    direction=np.take_along_axis(active[n:],sub[:,None,:],axis=1)[:,0,:]
    return dict(delta=delta,valid=seen,observed=obs[n:],publication=times[n:],stamp=d['keys'][z['ix']],
            weight=d['weight'][z['ix']],magnitude=mag,moment=sub,direction=direction)


def compute(t,s):
    h,z=history(t,s)
    out=dict(ix=z['ix'],ids=z['ids']);info=[]
    assert max(h['end'])<min(z['times'])
    for j,d in enumerate(sheets(t)):
        metrics=compile_issue(h,z,d)
        for k,a in metrics.items():out[str(j)+'_'+k]=a
        info.append(dict(key=d['key'],fields=['*']+d['fields'],n=int(metrics['observed'].sum()),
               valid=int(metrics['valid'][:,0].sum())))
    return out,dict(task=t,stage=s,n=len(z['ix']),history=len(h['ix']),issuers=info,
        sequence=digest(h['ids'].tolist()),last=int(max(h['end'])),first=int(min(z['times'])))


def mark(s):return ROOT/s/'complete.json'


def cfg(s):
    return dict(code=sha(Path(__file__)),data=sha(MARK),inputs=[sha(receipt(r))for r in STAGES[:STAGES.index(s)+1]],
        parents=[sha(Path(m.__file__))for m in (value_assimilate,value_anticipate,value_skills,
           value_last,value_cardsheet,value_wavegain)],stage=s,seed=SEED,seeds=list(SEEDS),
        penalty=L2,cap=BOUND,methods=list(METHODS),moments=list(MOMENTS),max_std=MAXSTD)


def run(s):
    f=mark(s);spec=cfg(s)
    if f.is_file():
        for t in TASKS:load(t,s)
        return
    assert not (OUT/'frozen.json').is_file()
    start=monotonic();files={}
    for t in TASKS:
        dest=f.parent/(t+'.npz');log=dest.with_suffix('.json')
        if not log.is_file():
            tic=monotonic();q,info=compute(t,s)
            if not dest.exists():save_npz(dest,**q)
            else:
                with np.load(dest,allow_pickle=False)as old:
                    for k,v in q.items():np.testing.assert_array_equal(old[k],v)
            publish(log,dict(spec=spec,info=info,hash=sha(dest),seconds=monotonic()-tic,utc=utc()))
        a=read(log)
        assert a['spec']==spec and sha(dest)==a['hash']
        files[t]=sha(log)
        print(utc(),s,t,len(a['info']['issuers']),round(monotonic()-start,1))
    publish(f,dict(spec=spec,files=files,utc=utc(),seconds=monotonic()-start))


@lru_cache(21)
def load(t,s):
    z=state(t,s);f=mark(s)
    p=f.parent/(t+'.npz');q=p.with_suffix('.json')
    primary=read(f);a=read(q)
    assert primary['spec']==a['spec']==cfg(s)and primary['files'][t]==sha(q)and sha(p)==a['hash']
    assert a['info']['last']<a['info']['first']==min(z['times'])
    with np.load(p,allow_pickle=False)as src:
        for k in ('ix','ids'):np.testing.assert_array_equal(z[k],src[k])
        issuers=[]
        for j,doc in enumerate(a['info']['issuers']):
            pred=str(j)+'_'
            attrs={k[len(pred):]:src[k]for k in src.files if k.startswith(pred)}
            issuers.append(doc|attrs)
    return z,issuers


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',nargs='+',choices=STAGES)
    for s in p.parse_args().stage:run(s)
