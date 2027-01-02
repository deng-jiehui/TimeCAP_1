"""Match similar settled forecasts with opposite outcomes. Replay queries before unsealing later periods."""
from value_eventsense import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,SECTION,INPUT,NEW,archive,Counter,memory,base,original,resolved,
    text,SUPPORT,LOW,SYSTEM as PAST,DIRECTIONS,curriculum,CLOSE,TRAIN,eligible,prior,combine,indices,
    subset_,batches,pay,accepted,bids,possible,reserve,reserve_force,amounts,TOL,MAXIMUM,ENOUGH,PREMIUM,
    RIDGE,SUPPORT_MIN,incidence,program,evidence,purchase,values,full)
import value_eventsense as source
from value_wirelearn import (NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,PRIMARY,PRIOR,ALWAYS,REDACT,
      mark,freeze,result,pick,review_calibration,evaluate,BOTH,SCHEME,EXTRA,STATS,TOPIC,TEXT,PAID,HIDDEN,MOVED)

import value_topicprobe,value_topicvalue,value_incrementbook,value_replyorder

from value_sensepay import opportunities,ledger as past_ledger,PREPARED
from value_purchases import KERNEL
from scipy.special import expit
import value_sensepay,value_purchases,value_actionloss

ROOT=SECTION/'pairs'
BANK=INPUT/'pairs'
FIT=ROOT/'fit.json'
EARLIER='prior'
LATER='continuation'


def link(p,lead,y,a,b):
    """Pair once within each lead. A pair cannot be reused within a class contrast."""
    i=np.flatnonzero(y==b);j=np.flatnonzero(y==a)
    assert np.all(p>0.)and a!=b
    similar=np.sqrt(p[i])@np.sqrt(p[j]).T
    valid=lead[i,None]==lead[None,j]
    r,c=np.where(valid)
    edge=np.argsort(-similar[r,c],kind='stable')
    paired=np.zeros(len(y),bool)
    u=[];v=[]
    for n in edge:
        f=i[r[n]];g=j[c[n]]
        if paired[f]or paired[g]:continue
        paired[f]=paired[g]=True
        u.append(f);v.append(g)
    l=np.array(u,int);r=np.array(v,int)
    assert paired.sum()==2*len(l)and np.all(lead[l]==lead[r])
    return l,r


def difference(p,x,valid,i,j,a,b):
    """One conditional evidence ratio. Account for the original odds and for mismatched risks."""
    g=np.log(p[:,b])-np.log(p[:,a])
    expected=expit(g[i]-g[j])
    aff=(np.sqrt(p[i])*np.sqrt(p[j])).sum(1)
    reliability=np.exp(-KERNEL*np.maximum(0.,1.-aff))*4.*expected*(1.-expected)
    paired=valid[i]&valid[j]
    dx=np.where(paired,x[i]-x[j],0.)
    # Each side can move one class up and one class down. Log odds therefore change by 2*step.
    derivative=(2.*(1.-expected)*reliability)@dx
    info=(4.*expected*(1.-expected)*reliability)@(dx*dx)
    weight=reliability@paired
    evidence=reliability[:,None]*np.sign(dx)
    value=evidence.sum(0)/np.sqrt((evidence**2).sum(0)+1.)
    coef=derivative/(info+2.*RIDGE)
    return dict(n=paired.sum(0),win=(dx>TOL).sum(0),loss=(dx<-TOL).sum(0),weight=weight,
            concordance=value,beta=coef,gradient=derivative,info=info)


def fit(z,x,count,m):
    p=z['p'].mean(0);y=z['y']
    ready=count>0
    lead=z['start']-z['times']
    k=p.shape[1];assert k>=2 and np.all(y>=0)
    generated={}
    for a in range(k):
        for b in range(a+1,k):
            i,j=link(p,lead,y,a,b)
            current=difference(p,x,ready,i,j,a,b)
            # Reuse exactly the same paired examples if the preferred outcome is reversed.
            generated[a,b]=current
            generated[b,a]=current|dict(win=current['loss'],loss=current['win'],
                **{name:-current[name]for name in ('concordance','beta','gradient')})
    rules=m['actions']
    params={key:np.array([generated[v['a'],v['b']][key][v['measure']]for v in rules])
            for key in generated[0,1]}
    d,f,s=program(rules,k)
    for key in ('concordance','beta','gradient'):params[key]*=s
    rev=params['win'].copy()
    params['win']=np.where(s>0,rev,params['loss'])
    params['loss']=np.where(s<0,rev,params['loss'])
    assert np.all(params['n']>=params['win']+params['loss'])
    return params


def change(z,x,count,m,c):
    d,f,s=program(m['actions'],z['p'].shape[-1])
    valid=count[:,f]>0
    surprise=x[:,f]*s
    allowed=(surprise>TOL)&valid
    effect=np.where(allowed,np.minimum(MAXIMUM,surprise*np.maximum(c['beta'],0.)),0.)
    shift=effect[:,:,None]*d[None]
    return dict(shift=shift,hit=valid,condition=allowed)


def transition(a,b,x,u,m):
    assert a['end'].max()<b['times'].min()
    cover=incidence(m['fields'],x.shape[1]).astype(float)
    values,count=source.innovation(a['p'].mean(0),x,b['p'].mean(0),u,cover)
    n=len(x);before=fit(a,values[:n],count[:n],m)
    return change(b,values[n:],count[n:],m,before),before,values[n:],count[n:]


def window(z,x,m):
    idx=base.split_times(z)
    parts=[np.flatnonzero(mask)for mask in idx]
    a,b=[subset_(z,j)for j in parts]
    i,j=parts
    out,left,y,n=transition(a,b,x[i],x[j],m)
    raw=pay(b,out['shift'])
    possible=opportunities(b,m['actions'])
    past=fit(b,y,n,m)
    return dict(first=left,next=past,boundary=int(a['end'].max()),start=int(b['times'].min()),
            latest=int(b['end'].max()),cost=possible.sum(0),seen=(possible&out['hit']).sum(0),
            acted=(possible&raw['active']).sum(0),gain=(possible*raw['brier']).sum(0),
            impact=(possible*raw['net']).sum(0),fixed=(possible*np.maximum(raw['net'],0.)).sum(0),
            harmed=-(possible*np.minimum(raw['net'],0.)).sum(0))


def all_rows(z,field,m):
    parts=[]
    for h,j in batches(z):
        if z['phase'][j[0]]!=1:continue
        a,b=subset_(z,h),subset_(z,j)
        before=int(a['end'].max())
        assert max(before,m['through'])<b['times'].min()
        u,c,x,n=transition(a,b,field[h],field[j],m)
        parts.append(pay(b,u['shift'])|u|dict(index=j,through=np.full(len(j),before),
                ids=b['ids'],x=x,n=n,beta=np.broadcast_to(c['beta'],u['hit'].shape)))
    return {k:np.concatenate([v[k]for v in parts],axis=0)for k in parts[0]}


def build(t):
    z=combine(t);m=curriculum()[t];old=past_ledger(t)
    x=full(t,z,m['fields'])
    book=window(z,x,m)
    traces=all_rows(z,x,m)
    u=subset_(z,traces['index'])
    assert book['latest']<u['times'].min()
    assert np.all(traces['through']<u['times'])
    assert u['end'].max()<prior(t,CLOSE)['times'].min()
    for k in ('ids','through','index'):np.testing.assert_array_equal(traces[k],old[k])
    marks=accepted(u,traces)
    can=opportunities(u,m['actions'])
    np.testing.assert_array_equal(can,old['can'])
    h=marks|dict(ids=u['ids'],times=u['times'],end=u['end'],index=traces['index'],cal=traces['p'],
            through=traces['through'],can=can,signal=traces['active'],raw_gain=traces['brier'],
            raw_net=traces['net'],direction=traces['sign'],condition=traces['condition'],seen=traces['hit'],
            n=traces['n'],x=traces['x'],beta=traces['beta'],fitted=amounts(traces))
    assert not np.any(h['active']&~h['condition'])
    return h,{k:({a:b.tolist()for a,b in v.items()}if isinstance(v,dict)else v.tolist()
               if isinstance(v,np.ndarray)else v)for k,v in book.items()}


def config():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),earlier=sha(PAST),
            ledger=sha(PREPARED),kernel=KERNEL,ridge=RIDGE,minimum=ENOUGH,cap=MAXIMUM,
            methods=[sha(Path(x.__file__))for x in (source,base,value_purchases,value_actionloss,
                  value_sensepay,value_topicvalue,value_incrementbook,value_replyorder)])


def file(t):return BANK/(t+'.npz')


def summary(t,h,book):
    n=h['can']
    for j,f in enumerate(curriculum()[t]['actions']):
        a=np.arange(len(n));r=n[:,j]
        col=curriculum()[t]['fields'][f['measure']]
        yield dict(task=t,idx=j,**f,metric=col['metric'],older=book['first']['concordance'][j],
          next=book['next']['concordance'][j],early_gain=book['gain'][j],early_net=book['impact'][j],
          active=int(h['active'][a,j].sum()),possible=int(r.sum()),touched=int(h['active'][r,j].sum()),
          changed=int(h['changed'][r,j].sum()),gain=float(h['gain'][r,j].sum()),
          net=float(h['delta'][r,j].sum()),direct_gain=float(h['raw_gain'][r,j].sum()),
          direct_net=float(h['raw_net'][r,j].sum()))


@lru_cache(1)
def preflight():
    tic=monotonic();spec=config();f=FIT
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        parents={};logs=[]
        for t in curriculum():
            path=f.parent/(t+'.json')
            if not path.exists():
                d,early=build(t)
                write_file(file(t),d)
                publish(path,dict(config=spec,practice=sha(file(t)),book=early,rows=list(summary(t,d,early))))
            j=read(path);assert spec==j['config']and sha(file(t))==j['practice']
            parents[t]=sha(path);logs+=j['rows']
            print(utc(),t,len(j['rows']),round(monotonic()-tic,2),flush=True)
        publish(f,dict(spec=spec,files=parents,receipt=table(f.with_suffix('.csv'),logs),utc=utc(),
                       seconds=monotonic()-tic))
    info=read(f)
    assert spec==info['spec']and info['receipt']==sha(f.with_suffix('.csv'))
    return info


@lru_cache(6)
def snapshot(t):
    f=FIT.parent/(t+'.json')
    assert preflight()['files'][t]==sha(f)
    meta=read(f);assert meta['practice']==sha(file(t))
    return meta['book']


@lru_cache(6)
def ledger(t):
    snapshot(t)
    with np.load(file(t),allow_pickle=False)as u:return dict(u)


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),preflight()['seconds'])
