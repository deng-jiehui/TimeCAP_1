"""Price one check at a time. Only settled first-period attempts can teach the writer."""
from value_counterboard import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,
    PAPER,CLOCKS,ZONE,KEEP,fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,HOME,PREVIOUS,POLICIES,STANDARD,items,EXTEND,
    batches,subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE,TOL,ENOUGH,accepted,
    combinations,normal,control,orientation,split_times,evidence)
from value_counterread import linked,VIEW
from value_countertopic import PLAN
from value_actionloss import START,UNIT,TRAIN_WIDTH
from value_replyloss import FIRST_PASS
import value_measurelines,value_topicprobe,value_assimilate,value_actionloss,value_counterboard

AREA=ZONE/'unit'
SUMMARY=AREA/'feedback.json'
SHELF=KEEP/'unit'
LABELS=('correction','class','direction','ready','acted','actual')


def pairs(k):
    return list(combinations(range(k),2))


def components(p,y,before,current,new):
    """Condition on existing probabilities. A signal can support either member of a class pair."""
    n=len(y)
    assert p.shape[0]==n==len(before)and current.shape[0]==len(new)
    e=np.eye(p.shape[1])
    d=np.stack([e[b]-e[a]for a,b in pairs(len(e))])
    m=p@d.T
    noise=p@(d*d).T-m*m
    innovations,valid=normal(before,new)
    x=control(p,current,innovations,valid)
    raw=x[:n].T@(d[:,y].T-m)
    power=(x[:n]*x[:n]).T@noise
    beta=raw/(power+2.*RIDGE)
    v=np.clip(x[n:,:,None]*beta[None],-MAXIMUM,MAXIMUM)
    assert not v[~valid[n:]].any()
    return dict(d=d,beta=beta,signal=x[n:],contrast=v,known=valid[n:])


def assess(a,v):
    # Category direction is fixed before the current labels are revealed.
    n,m,k=v['contrast'].shape
    x=(v['contrast'][:,:,:,None]*v['d'][None,None]).reshape(n,m*k,-1)
    credit=pay(a,x)
    ready=np.broadcast_to(v['known'][:,:,None],(n,m,k))
    sign=np.broadcast_to(np.sign(v['beta'])[None],(n,m,k))
    return dict(correction=credit['brier'].reshape(n,m,k),
            **{'class':credit['net'].reshape(n,m,k)},direction=sign.astype('i1'),
            ready=ready,acted=credit['active'].reshape(n,m,k),actual=v['contrast'])


def earlier(t):
    z=combine(t)
    p=z['p'].mean(0)
    labels,data=fields(t)
    ix=z['ix']
    x=data['value'][ix]
    # Data outside the early period are never read into a fitting batch or fed into a prompt.
    chunks=[]
    for old,j in batches(z):
        if z['phase'][j[0]]!=0:continue
        assert not z['phase'][old].any()and not z['phase'][j].any()
        assert z['end'][old].max()<z['times'][j].min()
        np.testing.assert_equal(z['times'][j],data['times'][ix[j]])
        assert (data['at'][ix[j]]<z['times'][j,None]).all()
        v=components(p[old],z['y'][old],x[old],p[j],x[j])
        result=assess(subset_(z,j),v)
        chunks.append(result|dict(index=j,through=np.full(len(j),int(z['end'][old].max()))))
    g={k:np.concatenate([r[k]for r in chunks])for k in chunks[0]}
    r=g['index']
    assert np.all(g['through']<z['times'][r])
    assert z['end'][r].max()<min(prior(t,TRAIN)['times'])
    return g|dict(ids=z['ids'][r],times=z['times'][r],end=z['end'][r])


def reductions(x,mask):
    nt=mask.sum(0);g=x['correction']*mask
    v=x['class']*mask
    return dict(gain=g.sum(0),energy=(g*g).sum(0),net=v.sum(0),
           better=np.maximum(v,0.).sum(0),worse=-np.minimum(v,0.).sum(0),
           scaled=g.sum(0)/(1.+np.sqrt((g*g).sum(0))),n=nt)


def notes(t,h):
    z=combine(t)
    x=fields(t)[1]['value'][z['ix']]
    early=z['phase']==0
    p=z['p'].mean(0)
    u=components(p[early],z['y'][early],x[early],p[:0],x[:0])
    sign=np.where(u['beta']<0,-1,1)
    keys=fields(t)[0]
    # Signed outcomes are priced without the benefit of flipping a past order's sign in hindsight.
    records=[]
    for f,r in ((1,'positive'),(-1,'negative'),(0,'adaptive')):
        mask=(h['direction']==f)&h['acted']if f else h['acted']
        info=reductions(h,mask)
        for j,key in enumerate(keys):
            for i,(a,b)in enumerate(pairs(p.shape[1])):
                records.append(dict(task=t,service=key['kind'],word=key['word'],slot=j,a=a,b=b,
                   unit=r,polarity=int(sign[j,i]),slope=float(u['beta'][j,i]),width=len(h['index']),
                   usable=int(h['ready'][:,j,i].sum()),n=int(info['n'][j,i]),
                   **{k:float(v[j,i])for k,v in info.items()if k!='n'}))
    return records

def config():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),fields=sha(folder(0)/'complete.json'),
         tasks=list(TASKS),eligible=sha(FIRST_PASS),units=list(LABELS),burn=[START,TRAIN_WIDTH],
         batch=UNIT,cap=MAXIMUM,ridge=RIDGE,minimum=MIN,previous=sha(VIEW),
         dependencies=[sha(Path(m.__file__))for m in (value_measurelines,value_topicprobe,
             value_assimilate,value_actionloss,value_counterboard)])


def path(t):return SHELF/(t+'.npz')


@lru_cache(1)
def learn():
    cfg=config();tic=monotonic()
    if not SUMMARY.exists():
        files={};all_=[]
        for t in TASKS:
            if t not in eligible():continue
            f=AREA/(t+'.json')
            if not f.exists():
                h=earlier(t)
                write_file(path(t),h)
                rows=notes(t,h)
                publish(f,dict(cfg=cfg,log=table(f.with_suffix('.csv'),rows),
                    attempts=len(h['ids']),until=int(h['end'].max()),file=sha(path(t))))
            v=read(f)
            assert v['cfg']==cfg and v['file']==sha(path(t))and v['log']==sha(f.with_suffix('.csv'))
            assert v['until']<min(prior(t,TRAIN)['times'])
            files[t]=sha(f)
            print(utc(),t,v['attempts'],round(monotonic()-tic,1),flush=True)
        publish(SUMMARY,dict(cfg=cfg,files=files,seconds=monotonic()-tic,utc=utc()))
    r=read(SUMMARY)
    assert r['cfg']==cfg
    return r


@lru_cache(7)
def held(t):
    f=AREA/(t+'.json')
    assert learn()['files'][t]==sha(f)
    v=read(f)
    assert v['file']==sha(path(t))and v['log']==sha(f.with_suffix('.csv'))
    with np.load(path(t),allow_pickle=False)as r:g=dict(r)
    i=g['index'];z=combine(t)
    np.testing.assert_array_equal(g['ids'],z['ids'][i])
    return g


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),learn()['seconds'])
