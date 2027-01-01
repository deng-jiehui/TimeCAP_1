"""Same purchased records and timestamps. Compare new information in the body with issuance and title."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY)
from value_topicviews import (DESK,DIGITS,CROWD,HEADER_ONLY,press,frequencies,stemming,panel,
                open_terms,match,ALL as LATEST)
from value_liveissue import (inventory,ability,origin,state,ledger as latest_memo,combine,TRAIN,
    CLOSE,STAGES,PHASES,PRIMARY,PRIOR,priced,DYNAMIC,EPSILON,strict,snapshot,freeze,
    UNIT,review_calibration,result,pick,delivery,measure,path as archive)
from value_livepair import (PLACE,MEASURE,FREE,EVEN,EARLIER,exposure,load_ as source,mark as acquired)
from value_lexprice import TRAINED
from value_lexfetch import phase
from value_assimilate import normal,RIDGE
from value_actionloss import (partitions,control,REGULARIZATION,MAXIMUM,evaluate)
from value_purchases import post_value
import value_lexprice,value_livepair,value_liveissue,value_assimilate,value_actionloss,value_purchases

ROOT=OUT/'byline'
FIELDS=('headline','latest','span','volume')
PUB=4
META='metadata'
ALL='joint'
SURPRISE='unique'
TIME='time'
VIEWS=(META,ALL,SURPRISE,TIME)
TRAINED_ON=ROOT/TRAIN/'complete.json'
EMPTY='-'


def metadata(keys,cut,d,public,tokens):
    # No document length, body hit counts, body-derived ranking value, current opinions, or stance.
    hit=d['hit']
    x=np.full((*hit.shape,len(FIELDS)),np.nan)
    site=np.full(hit.shape,EMPTY,dtype='U96')
    for j,a in enumerate(keys):
        c=a['channel'];i=np.flatnonzero(hit[:,j])
        if not len(i):continue
        assert np.all(d['at'][i,j]<cut[i])
        x[i,j,1]=np.log1p(cut[i]-d['at'][i,j])
        x[i,j,2]=np.log1p(d['span'][i,j])
        x[i,j,3]=np.log1p(d['bill'][i,j])
        if c!=DESK:
            site[i,j]=c
            continue
        w=tuple(sorted(set(stemming(s)for s in a['words'])))
        ids=d['id'][i,j]
        counts=tokens(ids,w,HEADER_ONLY)
        if len(w):x[i,j,0]=np.log1p(counts.sum(1)/1.1)*(counts>0.).mean(1)
        names=public['publisher'][ids]
        assert max(map(len,names))<=site.dtype.itemsize//4
        site[i,j]=names
    assert not np.any((site!=EMPTY)^hit)
    return x,site


def read_views(keys,cut,d):
    features,site=metadata(keys,cut,d,press(),frequencies)
    body=measure(d,keys)if keys else np.zeros((len(cut),0),float)
    return features,site,body


def truncate(t,s,keys,cut,d,views,request,cost,expected):
    features,site,body=views
    n=len(request);take=request>=0;i=np.flatnonzero(take)
    if len(i)==0:return views
    fee=d['bill'][i,request[i]]
    assert np.all(fee>=cost[i])
    j=i[(cost[i]>0)&(cost[i]<fee)]
    if not len(j):return views
    f=features.copy();x=body.copy()
    with open_terms()as(c,q):
        for v in j:
            a=int(request[v]);k=int(cost[v]);b=keys[a];assert b['channel']==CROWD
            token=tuple(b['words']);word=None if token==LATEST else ' '.join(token)
            ids=match(c,q,int(cut[v]),word,cap=k)
            assert len(ids)==k and ids[0]==d['latest'][v,a] and ids[-1]>d['id'][v,a]
            assert digest([CROWD,tuple(map(int,ids))])==expected[v]
            f[v,a,2]=np.log1p(cut[v]-q['at'][ids[-1]])
            f[v,a,3]=np.log1p(k)
            x[v,a]=panel(q['at'][ids],q['vote'][ids],cut[v])[2]
    return f,site,x


def standardize(p,u,x):
    n,j,k=x.shape
    flat=x.reshape(n,j*k)
    a,b=normal(flat[:len(p)],flat[len(p):])
    z=control(p,u,a,b)
    return z.reshape(x.shape),b.reshape(x.shape)


def standard(p,u,history,today):
    n=len(p);a,b,r=(np.concatenate(x)for x in zip(history,today,strict=True))
    active=(b!=EMPTY)
    # The dictionary of frequent publishers is fitted only on the earlier prefix.
    tags=np.full((*active.shape,PUB),np.nan)
    for j in range(active.shape[1]):
        old=Counter(b[:n,j][active[:n,j]].tolist())
        for k,(name,count)in enumerate(old.most_common(PUB)):
            tags[:,j,k]=np.where(active[:,j],(b[:,j]==name).astype(float),np.nan)
    fields,valid=standardize(p,u,np.concatenate((a,tags,r[:,:,None]),axis=-1))
    return fields,valid


def innovations(x,ok,n):
    features=x[:,:,:-1];body=x[:,:,-1]
    t=features[:n].transpose(1,0,2)
    s=t*ok[:n,:,-1].T[:,:,None]
    m=features.shape[-1]
    system=s.transpose(0,2,1)@s+np.eye(m)[None]*REGULARIZATION
    coefficients=np.linalg.solve(system,s.transpose(0,2,1)@body[:n].T[:,:,None])
    expected=(features.transpose(1,0,2)@coefficients)[:,:,0].T
    return np.where(ok[:,:,-1],body-expected,0.)[:,:,None]


def offset(p,y,x):
    # One joint Fisher step in the same offset multinomial model as the univariate reader.
    n,k=p.shape;d=x.shape[-1]
    a=x[:n].transpose(1,0,2)
    grad=a.transpose(0,2,1)@(np.eye(k)[y]-p)
    v=np.eye(k)[None]*p[:,None,:]-p[:,:,None]*p[:,None,:]
    prod=(a[:,:,:,None]*a[:,:,None,:]).reshape(len(a),n,d*d)
    fish=(prod.transpose(0,2,1)@v.reshape(n,k*k))
    H=fish.reshape(-1,d,d,k,k).transpose(0,1,3,2,4).reshape(-1,d*k,d*k)
    H=H+RIDGE*np.eye(d*k)[None]
    beta=np.linalg.solve(H,grad.reshape(-1,d*k,1)).reshape(-1,d,k)
    result=(x[n:].transpose(1,0,2)@beta).transpose(1,0,2)
    assert np.max(np.abs(result.sum(-1)),initial=0.)<1.e-7
    return result/np.maximum(1.,np.abs(result).max(-1,keepdims=True)/MAXIMUM)


def learn(p,y,history,u,today):
    if not history[1].shape[1]:
        return {v:(np.zeros((len(u),0,p.shape[1])),np.zeros((len(u),0),bool))for v in VIEWS}
    x,b=standard(p,u,history,today)
    result_={}
    for name,r,ok in ((META,x[:,:,:-1],b[:,:,:-1].any(-1)),(ALL,x,b.any(-1)),
          (SURPRISE,innovations(x,b,len(p)),b[:,:,-1]),(TIME,x[:,:,2:3],b[:,:,2])):
        delta=offset(p,y,r);seen=ok[len(p):]
        assert not np.any(delta[~seen])
        result_[name]=delta,seen
    return result_


def subset(a,rows):return tuple(x[rows]for x in a)


def train(t):
    src=ability(t);z=state(t,TRAIN);keys,_,_,d,_=inventory(t,TRAIN)
    views=read_views(keys,z['times'],d);p=z['p'].mean(0)
    keep=src['episodes'];y=np.full(len(p),-1,int);y[keep]=src['truth']
    np.testing.assert_array_equal(keep,np.arange(len(keep)))
    rows=defaultdict(list);ids=[]
    for history,active in partitions(z,keep):
        assert z['end'][history].max()<z['times'][active].min()
        learned=learn(p[history],y[history],subset(views,history),p[active],subset(views,active))
        for name,(delta,valid)in learned.items():
            g,f=evaluate(z,active,delta,y) if len(keys)else (np.zeros_like(valid,float),np.zeros_like(valid,float))
            rows[name+'_delta'].append(delta);rows[name+'_active'].append(valid)
            rows[name+'_brier'].append(g);rows[name+'_net'].append(f)
        ids.extend(active)
    np.testing.assert_array_equal(ids,src['example'])
    return {k:np.concatenate(v)for k,v in rows.items()}


def settings():
    return dict(algorithm=sha(Path(__file__)),data=sha(phase(TRAIN)),old=sha(TRAINED),seeds=list(SEEDS),
        seed=SEED,regularization=REGULARIZATION,ridge=RIDGE,limit=MAXIMUM,steps=UNIT,publishers=PUB,
        columns=list(FIELDS),reader=[sha(Path(m.__file__))for m in
            (value_livepair,value_assimilate,value_actionloss,value_purchases)])


def build():
    cfg=settings();f=TRAINED_ON;start=monotonic()
    if f.exists():assert read(f)['spec']==cfg;return
    files={}
    for t in TASKS:
        a=f.parent/(t+'.json');b=a.with_suffix('.npz')
        if not a.exists():
            data=train(t)
            if not b.exists():save_npz(b,**data)
            else:
                with np.load(b,allow_pickle=False)as tmp:
                    for key,v in data.items():np.testing.assert_array_equal(v,tmp[key])
            publish(a,dict(spec=cfg,data=sha(b)))
        assert read(a)==dict(spec=cfg,data=sha(b))
        files[t]=sha(a)
        print(utc(),t,round(monotonic()-start,2),flush=True)
    publish(f,dict(spec=cfg,files=files,seconds=monotonic()-start,utc=utc()))


@lru_cache(7)
def learned(t):
    a=read(TRAINED_ON);f=TRAINED_ON.parent/(t+'.json');b=f.with_suffix('.npz')
    assert a['spec']==settings() and a['files'][t]==sha(f)and read(f)['data']==sha(b)
    with np.load(b,allow_pickle=False)as temp:return dict(temp)


if __name__=='__main__':ArgumentParser().parse_args();build()
