"""Price counterfactual query results before showing their realised consequences to the proposer.

One field and one event class per hypothesis. A response can only update odds for the named class
against the complement. The composition of that complement stays fixed.
"""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from datetime import datetime,timezone
from hashlib import sha1,sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import csv,gzip,lzma,json,os,re,time,requests
from value_wireclock import PLAN,scope
from value_validity import BASE,TRAIN,CLOSE,PHASES,prior,informative,state,STAMP
from value_validity import (history,controls,posterior,normal,residual,freeze,snapshot,pick,result,strict,
        review_calibration,absent,delivery,moved,UNIT,MAXIMUM,EPSILON,infer,evaluate,PRIMARY,INCUMBENT,
        PRIOR,origin,STUDY,AUTOMATIC,softmax,logit,expit,product,chain)
from value_purchases import weights,value,ENOUGH
from value_skills import logits
from value_data import training,fixed
import value_wireclock,value_validity,value_trials,value_assimilate,value_actionloss,value_purchases
from value_euroclose import (WHERE,VAULT,SIGN,LIST,SOURCE,H,DELAY,LATER,HISTORY,raw,positions)
from value_facets import collection,NOTE,POINT,AERO,PAPER
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import words,token_score
from value_antecedent import project
import value_facets,value_euroclose,value_seek,value_recipe,value_voices
from value_regional import (HOME,RULES,CURRENT,CAUTION,EURO,DAYS,MIN,COLUMNS,EFFECTS,PHASE1,
    PHASE2,ASSIGN,CHUNK,period,before,desk,cards,mark as archives)
import value_regional
from scipy.special import ndtri

ROOT=HOME/'feedback'
EPS=1.e-10
CLAMP=2.
RIDGE=8.
MATERIAL='answer'
NUMBERS='age'
ERASE='withheld'
READ=(MATERIAL,NUMBERS)


def condition(row):
    q=row['p'].mean(0)
    return controls(row),q


def changes(x,u,c,h,p,y):
    """Measured surprise around the public prior. Fit univariate class-vs-rest partial odds."""
    n=len(x);k=p.shape[1]
    norm,ok=normal(x,u)
    res=residual(c,h,norm,ok).clip(-CLAMP,CLAMP)
    score=res[:n]
    g=score.T@(np.eye(k)[y]-p)
    info=(score**2).T@(p*(1.-p))
    beta=g/(RIDGE+info)
    skill=g/np.sqrt(1.+info)
    result=(res[n:,:,None]*beta[None]).clip(-MAXIMUM,MAXIMUM)
    assert np.all(result[~ok[n:]]==0.)
    return result,skill,ok[n:]


def readout(t,z,rule,method=MATERIAL):
    f,_=desk(t,rule)
    index=z['ix'];published=f['stamp'][index][:,f['offer']]
    seen=published>0
    age=z['times'][:,None]-published
    assert np.all(age[seen]>0)
    if method==MATERIAL:
        x=f['value'][index]
    elif method==NUMBERS:
        x=np.where(seen,np.log1p(age/H),np.nan)
    else:raise KeyError(method)
    assert np.all(seen[np.isfinite(x)])
    return x,seen


def training_data(t):
    z=prior(t)
    return z,training(t)[z['ix']]


def measures(t,h,rule,method=MATERIAL):
    x,_=readout(t,h,rule,method)
    n,m=x.shape
    c,p=condition(h)
    k=p.shape[1]
    return x,c,p,n,m,k


def forward(z,shift,ids,y):
    n,m,k=shift.shape
    g=np.zeros((n,m,k));f=np.zeros_like(g)
    update=np.zeros((n,m,k))
    for c in range(k):
        update[:,:,c]=shift[:,:,c]
        g[:,:,c],f[:,:,c]=evaluate(z,ids,update,y)
        update[:,:,c]=0.
    return g,f


def practice(t,rule):
    h,y=training_data(t)
    x,c,p,n,m,k=measures(t,h,rule)
    brier=np.zeros((n,m,k));net=brier.copy();delta=brier.copy()
    active=np.zeros((n,m),bool)
    last=np.zeros(n,int)
    use=np.zeros(n,bool)
    result=dict(brier=brier,net=net,delta=delta,active=active,last=last,use=use,
                ix=h['ix'],p=p,cut=h['times'],end=h['end'])
    groups=period(t)
    for v in (0,1):
        label=EFFECTS[v];sub=before(t,label)
        benchmark=np.zeros((m,k))
        if t in informative():
            _,benchmark,_=changes(x[sub],x[:0],c[sub],c[:0],p[sub],y[sub])
        result[label]=benchmark
        group=groups[v+1];origin=group[0]
        if t not in informative():continue
        for at in range(0,len(group),CHUNK):
            ids=group[at:at+CHUNK]
            past=np.flatnonzero(h['end']<h['times'][ids[0]])
            assert past.max()<ids[0]
            update,_,ok=changes(x[past],x[ids],c[past],c[ids],p[past],y[past])
            brier[ids],net[ids]=forward(h,update,ids,y)
            delta[ids]=update;active[ids]=ok;use[ids]=True
            last[ids]=h['end'][past].max()
            assert last[ids[0]]<h['times'][ids[0]]
        assert h['end'][sub].max()<h['times'][origin]
    return result


def future(t,s,rule,method,z):
    assert s in PHASES
    h,y=training_data(t)
    x,c,p,n,m,k=measures(t,h,rule,method)
    u,seen=readout(t,z,rule,method)
    assert h['end'].max()<z['times'].min()
    q,_,ok=changes(x,u,c,controls(z),p,y)
    if t not in informative():q[:]=0.;ok[:]=False
    return dict(shift=q,ok=ok,seen=seen)


def spec(rule):
    return dict(code=sha(Path(__file__)),library=sha(archives(rule)),base=sha(STAMP),
        dependencies=[sha(Path(m.__file__))for m in (value_regional,value_assimilate,value_actionloss)],
        cap=float(MAXIMUM),clamp=CLAMP,penalty=RIDGE,block=CHUNK,phase=list(EFFECTS),rule=rule,
        seed=SEED,seeds=list(SEEDS))


def mark(rule=CURRENT):return ROOT/rule/'complete.json'


def build(rule):
    start=monotonic();cfg=spec(rule);dest=mark(rule)
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    files={};rows=[]
    for t in TASKS:
        sig=dest.parent/(t+'.json');f=sig.with_suffix('.npz')
        if not sig.exists():
            d=practice(t,rule)
            if f.exists():
                with np.load(f,allow_pickle=False)as raw_:
                    for k,v in d.items():np.testing.assert_array_equal(raw_[k],v)
            else:save_npz(f,**d)
            row=dict(task=t,n=len(d['ix']),simulated=int(d['use'].sum()),tested=int(d['active'].sum()),
                        changed=int(np.sum(d['delta']!=0.)),second=len(period(t)[-1]))
            publish(sig,dict(spec=cfg,row=row,file=sha(f)))
        a=read(sig)
        assert a['spec']==cfg and a['file']==sha(f)
        files[t]=sha(sig);rows.append(a['row'])
        print(utc(),rule,t,rows[-1]['simulated'],rows[-1]['tested'],round(monotonic()-start,2),flush=True)
    publish(dest,dict(spec=cfg,files=files,table=table(dest.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-start))


@lru_cache(14)
def load(t,rule=CURRENT):
    dest=mark(rule);a=dest.parent/(t+'.json');f=a.with_suffix('.npz')
    assert read(dest)['spec']==spec(rule)and sha(a)==read(dest)['files'][t]and sha(f)==read(a)['file']
    with np.load(f,allow_pickle=False)as v:return dict(v)


if __name__=='__main__':
    p=ArgumentParser();p.parse_args()
    for rule in RULES:build(rule)
