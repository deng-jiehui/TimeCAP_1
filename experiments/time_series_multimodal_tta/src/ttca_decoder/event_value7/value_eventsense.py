"""Direction-specific queries about measurements that are unusual for the existing forecast."""
from value_contact import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,DEPOT,DATA,NEW,archive,Counter,memory,base,original,resolved,
    text,SUPPORT,LOW)
from value_wirelearn import (CLOSE,TRAIN,eligible,prior,combine,indices,subset_,batches,pay,accepted,
       bids,possible,reserve,reserve_force,amounts,TOL,MAXIMUM,ENOUGH,PREMIUM,normal,control,EPS)
import value_contact,value_topicprobe,value_actionloss,value_assimilate
from itertools import permutations

SECTION=DEPOT/'exceptions'
INPUT=DATA/'exceptions'
SYSTEM=SECTION/'older.json'
DIRECTIONS=('higher','lower')
RIDGE=value_topicprobe.RIDGE
SUPPORT_MIN=value_assimilate.MIN


def names(t):
    v=archive(t);h=memory(t)
    for g in np.unique(h['group'][h['mature']]):
        js=np.flatnonzero((h['group']==g)&h['mature'])
        j=js[0]
        assert len(set(v['issuer'][js]))==len(js)
        assert len(set(v['kind'][js]))==1 and len(set(v['field'][js]))==1
        tag=str(v['name'][j]if len(js)>1 else v['origin'][j])
        yield dict(group=int(g),idx=js.tolist(),metric=str(v['field'][j]),source=tag,
                category=str(v['kind'][j]),sources=list(map(str,v['key'][js])))


def actions(g,n):
    return [dict(measure=j,a=a,b=b,direction=d)
        for a,b in permutations(range(n),2)for j in range(g)for d in DIRECTIONS]


def catalogue(t):
    z=combine(t);m=list(names(t));n=z['p'].shape[-1]
    return dict(fields=m,actions=actions(len(m),n),through=int(memory(t)['last']))


def incidence(m,width):
    h=np.zeros((width,len(m)),bool)
    for j,r in enumerate(m):h[r['idx'],j]=True
    assert not (h.sum(1)>1).any()
    return h


def selected(v,i,active,m):
    # A repeated edition is not a second piece of news. The earlier edition can only veto, never replace.
    ready=np.zeros((len(i),len(v['field'])),bool)
    seen=np.zeros_like(active);cost=np.zeros_like(active,int);time=cost.copy();number=cost.copy()
    for j,r in enumerate(m):
        rows=np.flatnonzero(active[:,j])
        if not len(rows):continue
        idx=np.array(r['idx'],int)
        coords=np.ix_(i[rows],idx)
        prev=np.ix_(np.maximum(0,i[rows]-1),idx)
        valid=v['row'][coords]>0
        repeated=((v['row'][coords]==v['row'][prev])&(v['other'][coords]==v['other'][prev]))
        use=valid&(~repeated|(i[rows,None]==0))
        ready[np.ix_(rows,idx)]=use
        seen[rows,j]=use.any(1)
        cost[rows,j]=(v['bill'][coords]*use).sum(1)
        time[rows,j]=(v['when'][coords]*use).max(1)
        number[rows,j]=use.sum(1)
    assert np.array_equal(number>0,seen)and np.array_equal(cost>0,seen)
    assert not np.any(time>=v['time'][i,None])
    return dict(ticket=ready,seen=seen,bill=cost,latest=time,count=number)


def values(v,i,d):
    r,j=np.where(d['ticket'])
    x=np.full(d['ticket'].shape,np.nan)
    x[r,j]=v['x'][i[r],j]
    assert np.array_equal(np.isfinite(x),d['ticket'])
    return x


def purchase(t,z,m,active=None):
    d=archive(t);i=indices(t,z)
    if active is None:active=np.ones((len(i),len(m)),bool)
    return selected(d,i,active,m)


def full(t,z,m):
    return values(archive(t),indices(t,z),purchase(t,z,m))


def innovation(p,x,q,u,cover):
    # Individual publication magnitudes can have different units. Average only their rank residuals.
    rank,ok=normal(x,u)
    score=control(p,q,rank,ok)
    present=ok.astype(float)@cover
    net=score@cover
    return net/np.maximum(1.,present),present.astype(int)


def program(actions_,k):
    a=np.array([v['a']for v in actions_],int)
    b=np.array([v['b']for v in actions_],int)
    assert np.all(a!=b)and np.min(a)>=0 and np.min(b)>=0 and np.max(a)<k and np.max(b)<k
    f=np.array([v['measure']for v in actions_],int)
    signs=np.array([1. if v['direction']==DIRECTIONS[0]else -1. for v in actions_])
    assert all(v['direction']in DIRECTIONS for v in actions_)
    return np.eye(k)[b]-np.eye(k)[a],f,signs


def evidence(p,y,x,q,u,m,actions_,return_signal=False):
    d,f,signs=program(actions_,p.shape[1])
    score,known=innovation(p,x,q,u,incidence(m,x.shape[1]).astype(float))
    n=len(y);assert n==len(p)==len(x)
    active=known[:,f]>0
    positive=np.maximum(0.,score[:,f]*signs)
    g,h,coef=value_topicprobe.gradients(positive[:n],p,y,d,active[:n])
    inc=np.minimum(MAXIMUM,positive[n:]*coef)
    z=inc[:,:,None]*d
    assert not np.any(z[~active[n:]])
    result=dict(shift=z,hit=active[n:],condition=positive[n:]>TOL)
    if return_signal:result.update(association=g,information=h,coefficient=coef,
                   mean=score[n:],count=known[n:])
    return result


def payoff(t):
    z=combine(t);model=catalogue(t)
    old,after=base.split_times(z)
    a,b=[subset_(z,np.flatnonzero(mask))for mask in (old,after)]
    assert a['end'].max()<b['times'].min()and b['end'].max()<prior(t,TRAIN)['times'].min()
    m=model['fields'];h=full(t,a,m);u=full(t,b,m)
    out=evidence(a['p'].mean(0),a['y'],h,b['p'].mean(0),u,m,model['actions'],True)
    raw=pay(b,out['shift'])
    y=b['y'][None,:,None];p=b['p'][:,:,None]
    from value_incrementbook import moved
    q=moved(p,out['shift'][None])
    pred=(b['off'][:,:,None]+b['slope'][:,:,None]*q).argmax(-1)
    left=b['pred'][:,:,None]==y;right=pred==y
    fixes=(~left&right).sum((0,1));harms=(left&~right).sum((0,1))
    np.testing.assert_allclose(raw['net'].sum(0),(fixes-harms)/len(SEEDS),atol=TOL)
    use=dict(available=out['hit'].sum(0),encounter=out['condition'].sum(0),
             applied=raw['active'].sum(0),coefficient=out['coefficient'],
             gain=2*raw['brier'].sum(0),fix=fixes,harm=harms)
    return model|dict(stats={k:v.tolist()for k,v in use.items()},n=len(b['ix']),
                     cutoff=int(a['end'].max()),start=int(b['times'].min()))


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),scale=RIDGE,threshold=LOW,
        normalize=SUPPORT_MIN,cap=MAXIMUM,menu=sha(SUPPORT),old=sha(NEW),parents=[
          sha(Path(m.__file__))for m in (base,value_contact,value_actionloss,value_assimilate,value_topicprobe)])


@lru_cache(1)
def curriculum():
    cfg=spec();tic=monotonic()
    if not SYSTEM.exists():
        assert not (OUT/'frozen.json').exists()
        models={};rows=[]
        for t in TASKS:
            if t not in eligible():continue
            v=models[t]=payoff(t)
            for i,r in enumerate(v['actions']):
                fields=v['fields'][r['measure']]
                rows.append(dict(task=t,slot=i,**r,source=fields['source'],metric=fields['metric'],
                       **{k:u[i]for k,u in v['stats'].items()}))
            print(utc(),t,len(v['fields']),v['n'],np.sum(np.array(v['stats']['gain'])>0),flush=True)
        publish(SYSTEM,dict(cfg=cfg,book=models,key=digest(models),rows=table(SYSTEM.with_suffix('.csv'),rows),
              utc=utc(),seconds=monotonic()-tic))
    u=read(SYSTEM)
    assert cfg==u['cfg']and u['key']==digest(u['book'])and u['rows']==sha(SYSTEM.with_suffix('.csv'))
    return u['book']


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),len(curriculum()))
