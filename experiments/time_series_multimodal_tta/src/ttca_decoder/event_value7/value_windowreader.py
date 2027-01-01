"""Repay only the part of each independently issued signal not already in the prior."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
    training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_backcast import absent,delivery,moved
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,infer,evaluate)
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_purchasestudy import TRIAL as STUDY
from value_stipulate import TRIAL as AUTOMATIC
from value_cardsheet import load as issues,MARK as TABLES
from value_casebook import resolve
from scipy.special import softmax,logit,expit
from itertools import product,chain
import value_cardsheet,value_assimilate,value_casebook,value_trials,value_actionloss
from value_validity import (HOUSE,CLOCK,UNITARY,MEASURES,FORWARD,STRIDE,FIRST,NEED,BASE,
       METRICS as raw_fields,prior,marker as document,lock as archive,load as risk,frames)
from value_pagefit import gain
from value_skills import logits
from value_purchases import weights,value,ENOUGH
import value_validity,value_pagefit,value_purchases

DEST=HOUSE/'surprises'
READER=8.
FLOOR=1.e-4
MEAN_CHANNEL=0
PEAK_CHANNEL=1
EXCLUDE='metadata'
BASIS=(*MEASURES,EXCLUDE)
WRITTEN=(*PHASES,BASE)


def threshold(a):
    return a/np.maximum(1.,np.abs(a).max(-1,keepdims=True)/MAXIMUM)


def raw(t,s,method):
    z=prior(t)if s==BASE else state(t,s)
    n=len(z['ix'])
    old=risk(t,s)
    np.testing.assert_array_equal(old['ix'],z['ix'])
    # one time point, one realisation. Never count model seeds as observations.
    ok=np.isfinite(old[CLOCK][0,:,:,0,0])
    stamp=np.stack([r['time'][z['ix']]for r in issues(t)],axis=1)
    age=((z['times'][:,None]-stamp)/DAY)
    assert np.all(age[ok]>0)and np.all(stamp[ok]>0)
    if method==EXCLUDE:
        # availability, title and issuer index are implicit, publication age is the only numeric input
        return np.where(ok[:,:,None],np.log1p(age.clip(min=0))[:,:,None],np.nan),ok
    q=old[method].mean(0)
    assert np.all(np.isfinite(q)==ok[:,:,None,None])
    assert np.all((q[ok]>=0)&(q[ok]<=1.+EPSILON))
    if q.shape[-1]==2:q=q[:,:,:,1:]
    v=logit(np.clip(q,FLOOR,1.-FLOOR))
    return v.reshape(n,len(issues(t)),-1),ok


def correct(x,u,base,now,y,context,new_context):
    n=len(x);m=x.shape[1];k=base.shape[1];size=len(u)
    norm,mask=normal(x.reshape(n,-1),u.reshape(size,-1))
    r=residual(context,new_context,norm,mask).reshape(n+size,m,-1)
    used=mask.reshape(n+size,m,-1).any(-1)
    shift=np.zeros((size,m,k))
    a=logits(base)
    for j in range(m):
        keep=used[:n,j]
        if keep.sum()<NEED:continue
        z=r[:,j]
        magnitude=np.sqrt((z[:n]**2).sum()/max(keep.sum(),1))
        z=z/max(magnitude,1.)
        coeff=gain(z[:n],y,a,READER)
        shift[:,j]=threshold(z[n:]@coeff)
    assert not np.any(shift[~used[n:]])
    assert np.all(np.isfinite(shift))
    return shift


def growing(z):
    n=len(z['ix'])
    for j in range(n*2//5,n,UNIT):
        later=np.arange(j,min(j+UNIT,n))
        older=np.flatnonzero(z['end']<z['times'][j])
        assert (older<j).all()
        yield older,later


def calculate(t,s,mode):
    h=prior(t);z=h if s==BASE else state(t,s)
    x,_=raw(t,BASE,mode);u,ok=raw(t,s,mode)
    n,m=ok.shape;k=z['p'].shape[-1]
    shifts=np.zeros((n,m,k))
    ready=np.zeros(n,bool)
    y=training(t)[h['ix']]
    p=h['p'].mean(0);q=z['p'].mean(0)
    a,b=controls(h),controls(z)
    blocks=growing(z) if s==BASE else [(np.arange(len(y)),np.arange(n))]
    last=np.zeros(n,int)
    for older,later in blocks:
        last[later]=h['end'][older].max()
        assert (last[later]<z['times'][later]).all()
        shifts[later]=correct(x[older],u[later],p[older],q[later],y[older],a[older],b[later])
        ready[later]=True
    active=ok&ready[:,None]
    assert np.all(shifts[~active]==0.)
    out=dict(ix=z['ix'],ids=z['ids'],last=last,active=active,ready=ready,delta=shifts)
    if s==BASE:
        g,f=evaluate(h,np.arange(n),shifts,y)
        out.update(brier=g,net=f,prob=p,cut=z['times'],end=z['end'])
    return out


def spec(s):
    return dict(code=sha(Path(__file__)),prior=sha(archive(BASE)),documents=sha(archive(s)),stage=s,
        software=[sha(Path(m.__file__))for m in (value_validity,value_pagefit,value_assimilate,value_actionloss)],
        ridge=READER,floor=FLOOR,minimum=NEED,unit=UNIT,cap=float(MAXIMUM),seed=SEED,
        seeds=list(SEEDS),modes=list(BASIS))


def marker(s):return DEST/s/'complete.json'


def build(s):
    mark=marker(s);tic=monotonic();config=spec(s)
    if mark.exists():
        assert read(mark)['spec']==config
        return
    rows=[];files={}
    for t in TASKS:
        for mode in BASIS:
            tic_=monotonic();name=t+'_'+mode
            f=mark.parent/(name+'.npz');m=f.with_suffix('.json')
            if not m.exists():
                d=calculate(t,s,mode)
                row=dict(task=t,method=mode,n=int(d['ready'].sum()),seen=int(d['active'].sum()),
                     effect=int((abs(d['delta']).max(-1)>EPSILON).sum()),seconds=monotonic()-tic_)
                if s==BASE:row.update(brier=float(d['brier'].sum()),net=float(d['net'].sum()))
                if f.exists():
                    with np.load(f,allow_pickle=False)as old:
                        for k,v in d.items():np.testing.assert_array_equal(old[k],v)
                else:save_npz(f,**d)
                publish(m,dict(spec=config,table=row,file=sha(f)))
            manifest=read(m)
            assert manifest['spec']==config and sha(f)==manifest['file']
            files[name]=sha(m);rows.append(manifest['table'])
        print(utc(),t,s,rows[-3]['effect'],round(monotonic()-tic,2),flush=True)
    publish(mark,dict(spec=config,files=files,summary=table(mark.with_suffix('.csv'),rows),
                      utc=utc(),seconds=monotonic()-tic))


@lru_cache(64)
def open_(t,s,mode):
    meta=marker(s);key=t+'_'+mode
    f=meta.parent/(key+'.npz');m=f.with_suffix('.json')
    assert sha(m)==read(meta)['files'][key] and sha(f)==read(m)['file']
    with np.load(f,allow_pickle=False)as doc:return {name:doc[name]for name in doc}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=WRITTEN);a=p.parse_args()
    for s in a.stages:build(s)
