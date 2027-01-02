"""Search for one observation and estimate what a second observation could still add."""
from value_crosscredit import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    estimates,inputs,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order,SUMMARY,run,credit,witnesses)
import value_crosscredit,value_casequestions,value_gaugeask
from value_crossproposal import display
from value_topiccredit import split_times
from value_issuelexicon import stable
from value_soloarchive import weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,unique_int
from value_crossoptions import bids
import value_crossforecast,value_crossproposal,value_issuelexicon,value_soloarchive

from value_pricewire import BASE,ARCHIVE,START as LISTED,NEW,listings,indices,build
from value_assimilate import MIN,RIDGE as PENALTY,EPS
from value_actionloss import infer,REGULARIZATION
from value_crossproposal import intro
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_pricewire,value_assimilate,value_actionloss,value_topiccredit

LEDGER=BASE/'residuals.json'
SAMPLES=ARCHIVE/'support'
RAW='raw'
EXCESS='remaining'


def association(x,ok,y):
    # Partial correlation on common records. Missing rows cannot score.
    n=ok.sum(0)
    xt=x.T@y
    xx=(x*x).sum(0)
    yy=ok.T@(y*y)
    xy=xt-(x.sum(0)/np.maximum(n,1))[:,None]*(ok.T@y)
    vx=np.maximum(0.,xx-x.sum(0)**2/np.maximum(n,1))
    vy=np.maximum(0.,yy-(ok.T@y)**2/np.maximum(n[:,None],1))
    denom=np.sqrt(vx[:,None]*vy)
    valid=(n>=K)&(vx>EPS)
    return np.where(valid[:,None],xy/np.maximum(EPS,denom),0.).clip(-1.,1.),valid


def conditional(x,ok,first):
    if first<0:return x,ok
    # Center and project on the first answer, including a constant per candidate.
    usable=ok&ok[:,first,None]
    n=usable.sum(0).clip(min=1)
    z=x[:,first,None]*usable;a=x*usable
    z-=usable*(z.sum(0)/n);a-=usable*(a.sum(0)/n)
    slope=(a*z).sum(0)/np.maximum(EPS,(z*z).sum(0))
    rem=a-z*slope
    assert np.max(abs(rem[:,first]))<1.e-6
    return rem,usable


def correlations(x,ok,labels,first=-1):
    q,d=conditional(x,ok,first)
    m=labels.shape[1]
    y=(labels[:,:,None]-labels[:,None,:]).reshape(len(q),-1)
    corr,v=association(q,d,y)
    return corr.reshape(len(v),m,m),v,d.sum(0)


def panels(t):
    z=combine(t);v=listings(t)
    train=z['phase']==0
    idx=indices(t,z)
    raw=v['x'][idx[train]]
    p=z['p'].mean(0)[train];y=z['y'][train]
    assert train.sum()>0 and t in eligible()and y.min()>=0
    assert z['end'][train].max()<z['times'][~train].min()
    # Both halves are summaries of the older proposal period, never used to score those rows.
    x,ok=normal(raw,raw[:0]);centered=control(p,p[:0],x,ok)
    labels=np.eye(p.shape[1])[y]-p
    segments=np.stack([a[train]for a in split_times(z)])
    names=list(dict.fromkeys(zip(v['kind'],v['field'])))
    group=np.array([names.index((k,s))for k,s in zip(v['kind'],v['field'])])
    count,flag,n=measure(centered,ok,segments,labels)
    keep=flag.all(0)
    return dict(x=centered,ok=ok,labels=labels,segments=segments,counts=n,corr=count,
        enough=keep,group=group,idx=idx[train],last=z['end'][train].max(),ids=z['ids'][train])


def measure(x,ok,segments,labels,first=-1):
    a=[correlations(x[h],ok[h],labels[h],first)for h in segments]
    return tuple(np.stack(v)for v in zip(*a))


def filename(t):return SAMPLES/(t+'.npz')


def settings():
    return dict(archive=sha(LISTED),code=sha(Path(__file__)),threshold=K,rank_min=MIN,
          seed=SEED,seeds=list(SEEDS),penalty=PENALTY,regularization=REGULARIZATION,parents=[
          sha(Path(q.__file__))for q in (value_pricewire,value_actionloss,value_assimilate,value_topiccredit)])


@lru_cache(1)
def learn():
    clock=monotonic();build();cfg=settings()
    if not LEDGER.exists():
        assert not (OUT/'frozen.json').exists()
        files={};logs=[]
        for t in TASKS:
            if t not in eligible():continue
            f=filename(t);m=LEDGER.parent/(t+'_fields.json')
            if not m.exists():
                model=panels(t);a=listings(t)
                write_file(f,model)
                rows=[]
                for k in sorted(set(a['kind'])):
                    v=(a['kind']==k)&model['enough']
                    rows.append(dict(task=t,kind=k,fields=int(v.sum()),events=len(set(model['group'][v])),
                        reports=len(set(a['issuer'][v])),earliest=int(model['segments'][0].sum()),
                        later=int(model['segments'][1].sum()),through=int(model['last'])))
                publish(m,dict(cfg=cfg,digest=sha(f),rows=rows))
            d=read(m)
            assert d['cfg']==cfg and d['digest']==sha(f)
            files[t]=sha(m);logs+=d['rows']
        publish(LEDGER,dict(cfg=cfg,files=files,table=table(LEDGER.with_suffix('.csv'),logs),
                     utc=utc(),seconds=monotonic()-clock))
    u=read(LEDGER)
    assert cfg==u['cfg']and u['table']==sha(LEDGER.with_suffix('.csv'))
    return u


@lru_cache(6)
def memory(t):
    m=LEDGER.parent/(t+'_fields.json');f=filename(t)
    assert sha(m)==learn()['files'][t]and read(m)['digest']==sha(f)
    with np.load(f,allow_pickle=False)as a:return dict(a)


@lru_cache(500)
def first_left(t,j):
    a=memory(t)
    if j<0:return a['corr'],a['enough'],a['counts']
    d=listings(t)
    assert a['enough'][j]
    c,ok,n=measure(a['x'],a['ok'],a['segments'],a['labels'],j)
    # A follow-up must refer to a different reporting entity. Restrict it to independently available records.
    return c,ok.all(0)&a['enough']&(d['issuer']!=d['issuer'][j]),n


def screen(t,r,first=-1):
    x,mask,n=first_left(t,int(first))
    h=x[:,:,r['b'],r['a']]
    stat=stable(h)*np.sqrt(n.min(0))
    return h,mask,n,stat


def name(v,j):
    return str(v['key'][j])+' '+str(v['field'][j])


def groups(t,r,first=-1):
    v=listings(t);a=memory(t);corr,valid,count,s=screen(t,r,first)
    rows=[]
    for i in np.unique(a['group'][valid]):
        j=np.flatnonzero(valid&(a['group']==i))
        label=str(v['name'][j[0]])+' | '+str(v['field'][j[0]])
        # Include the reporter when it is the only one in this family.
        if len(j)==1:label=str(v['origin'][j[0]])+' | '+str(v['field'][j[0]])
        rows.append(dict(caption=label,index=int(i),n=len(j),
                estimate=corr[:,j].mean(1).tolist(),sample=count[:,j].min(1).tolist()))
    return rows


def auto(t,r,first=-1,rank=None,limit=None):
    h,ok,n,stat=screen(t,r,first)
    if limit is not None:ok=ok&limit
    opt=np.flatnonzero(ok)
    if not len(opt):return -1
    order=opt[np.lexsort((opt,-np.abs(h[:,opt].mean(0)),-stat[opt]))]
    if rank is None:rank=r['aim']+len(MOTIVE)*int(r['a']>r['b'])
    return int(order[rank%len(order)])


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),learn()['seconds'])
    print(LEDGER.with_suffix('.csv').read_text())
