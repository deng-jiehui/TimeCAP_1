"""Turn a topic into a directional search. The archive access limit is fixed, the wording is open."""
from value_topicmore import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,digest,SPEC,TRAIN,EARLY,CLOSE,POINT,WX,GROUP,CONTRACT,PAPER,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,COUNT,vocab,links,eligible,services,prior,combine,write_file,
    ROOT_,ADDED,OLD,NEW,NEWWORD,APPEND,END,records,expansion,acquire)
from value_topiccredit import evidence,split_times,MIN,TOL,ENOUGH
from value_sethistory import batches,subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE
from value_actionloss import normal,control
from itertools import combinations
import value_topicmore,value_topiccredit,value_actionloss,value_sethistory

STUDY=ROOT_/'policy'
SHEET=STUDY/'directions.json'
ARCHIVE=STUDY/'training.json'
LAUNCH='initial'
DIRECT='_direct'
AUTO='automatic'
LEARNED='learn_sign'
OPEN_ONLY='free_source'
ALLAT=(*ALL,*(k+DIRECT for k in ALL),LAUNCH,OPEN_ONLY,AUTO,LEARNED)
TERM='same_words'
QUESTION='same_topic'
PAIR='same_service'
CROSS=(TERM,QUESTION,PAIR)
LIMITS=range(1,COUNT+1)


def orientation(delta):
    # Unit prior signs, estimated on the early training prefix. Prefer agreement at both times.
    assert delta.shape[0]==2
    x,y=delta
    lower=np.minimum(np.abs(x),np.abs(y))
    stable=np.where(x*y>0.,lower,0.)
    rank=np.lexsort((np.arange(len(x)),-np.abs(x+y),-stable))
    return np.where(x+y<0.,-1,1),rank


def profile(t):
    fields,g=records(t)
    z=combine(t)
    halves=split_times(z)
    before=[np.flatnonzero(h)for h in halves]
    assert max(z['end'][before[1]])<min(prior(t,TRAIN)['times'])
    x=g['value']
    h=[evidence(x[z['ix'][i]],z['p'][:,i].mean(0),z['y'][i])[0]for i in before]
    return fields,np.stack(h),max(z['end'][before[1]])


def key(k,a,b,weights):
    ordered=sorted(weights)
    if a>b:a,b=b,a;ordered=[(j,-s)for j,s in ordered]
    assert a<b and len(ordered)in LIMITS
    assert len({j for j,s in ordered})==len(ordered)and all(abs(s)==1 for j,s in ordered)
    return k,int(a),int(b),tuple((int(j),int(s))for j,s in ordered)


def design(t):
    fields,h,end=profile(t)
    options={k:[]for k in ALLAT};pool={};subsets={k:{}for k in CROSS}
    lookup={tuple(c):j for j,c in enumerate(fields)}
    candidates=vocab()[0][t]
    permutations={}
    def save(k,a,b,series):
        point=key(k,a,b,series)
        return pool.setdefault(point,len(pool))
    def automatic(k,a,b,n):
        sign,ids=permutations[a,b,k]
        return save(k,a,b,[(i,sign[i])for i in ids[:n]])
    for a,b in combinations(range(h.shape[-1]),2):
        orientation_=h[:,:,b]-h[:,:,a]
        for k,names in candidates.items():
            sign,rank=orientation(orientation_)
            available=set(lookup[k,u]for u in names)
            ix=[j for j in rank if j in available]
            assert len(ix)>=COUNT
            permutations[a,b,k]=(sign,ix)
            permutations[b,a,k]=(-sign,ix)
            for n in LIMITS:options[AUTO].append(automatic(k,a,b,n))
    requests=[]
    for r in expansion():
        if r['t']!=t:continue
        k,a,b,arm=(r[j]for j in ('kind','a','b','arm'))
        request=dict(slot=r['slot'],arm=arm,kind=k,source=r['source'],valid=r['result'],code=-1,direct=-1)
        requests.append(request)
        if not r['topic']:continue
        sign,_=permutations[a,b,k]
        def estimated(words):
            return save(k,a,b,[(lookup[k,w],sign[lookup[k,w]])for w in words])
        direct=estimated(r['direct'])
        options[arm+DIRECT].append(direct)
        request['direct']=direct
        if r['result']!='valid':continue
        words=r['positive']+r['negative'];n=len(words)
        program=save(k,a,b,[(lookup[k,w],1 if w in r['positive']else -1)for w in words])
        options[arm].append(program)
        request['code']=program
        if arm!=TRUE:continue
        same=estimated(words)
        options[LEARNED].append(same)
        if r['source']==OLD:options[LAUNCH].append(program)
        if r['service']==OPEN:options[OPEN_ONLY].append(program)
        # Ties: match the first proposing topic, never choose a comparator on realized utility.
        for name,j in ((TERM,same),(QUESTION,estimated(r['direct'][:n])),(PAIR,automatic(k,a,b,n))):
            subsets[name].setdefault(str(program),j)
    ids=[dict(kind=k,a=a,b=b,idx=[j for j,v in weights],sign=[v for j,v in weights],
             terms=[fields[j][1]for j,v in weights])for k,a,b,weights in pool]
    for u in ids:assert all(fields[j][0]==u['kind']for j in u['idx'])
    for group,pairs in subsets.items():
        assert set(map(int,pairs))==set(options[TRUE])
        for j,h in pairs.items():
            q,r=ids[int(j)],ids[h]
            for k in ('kind','a','b'):assert q[k]==r[k]
            assert len(q['idx'])==len(r['idx'])
            if group==TERM:assert q['idx']==r['idx']
    return dict(ids=ids,options={k:list(dict.fromkeys(v))for k,v in options.items()},matched=subsets,
                through=int(end),map=requests)


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),questions=sha(APPEND),material=sha(END),
        ridge=RIDGE,bound=MAXIMUM,minimum=MIN,budget=COUNT,books=list(ALLAT),
        parents=[sha(Path(m.__file__))for m in
         (value_topicmore,value_topiccredit,value_actionloss,value_sethistory)])


@lru_cache(1)
def sheets():
    spec=config()
    if not SHEET.exists():
        tic=monotonic();p={}
        for t in TASKS:
            if t in eligible():
                p[t]=design(t)
                print(utc(),t,len(p[t]['ids']),round(monotonic()-tic,1),flush=True)
        publish(SHEET,dict(spec=spec,data=p,hash=digest(p),seconds=monotonic()-tic,utc=utc()))
    q=read(SHEET)
    assert q['spec']==spec and q['hash']==digest(q['data'])
    return q['data']


def axes(ids,n,k):
    w=np.zeros((n,len(ids)))
    d=np.zeros((len(ids),k))
    for j,v in enumerate(ids):
        i=v['idx']
        assert i and len(i)==len(set(i))and min(i)>=0 and max(i)<n
        w[i,j]=np.array(v['sign'])/np.sqrt(len(i))
        d[j,v['b']]=1.;d[j,v['a']]=-1.
    return w,d


def gradients(x,prior,y,d,active):
    # One nonnegative Fisher coefficient per question. Contrary association cannot secretly reverse a term.
    mean=prior@d.T
    model=prior@(d*d).T-mean**2
    target=d[:,y].T
    assert np.all(np.abs(x[~active])==0)
    gradient=np.sum(x*(target-mean),axis=0)
    information=np.sum(x**2*model,axis=0)
    scale=np.maximum(gradient,0.)/(information+2.*RIDGE)
    return gradient,information,scale


def update(before,y,old,current,new,ids):
    n=len(y)
    assert len(before)==len(old)==n and len(current)==len(new)
    w,d=axes(ids,old.shape[1],before.shape[1])
    all_,ok=normal(old,new)
    residual=control(before,current,all_,ok)
    x=residual@w
    observed=ok.astype(float)@(w!=0.).astype(float)
    active=observed>0
    assert np.all(x[~active]==0.)
    g,h,scale=gradients(x[:n],before,y,d,active[:n])
    z=np.clip(x[n:]*scale,-MAXIMUM,MAXIMUM)
    direction=z[:,:,None]*d[None]
    assert not np.any(direction[~active[n:]])
    return dict(shift=direction,hit=active[n:],known=observed[n:].astype(int),signal=x[n:],
        score=np.broadcast_to(g,z.shape),info=np.broadcast_to(h,z.shape),beta=np.broadcast_to(scale,z.shape))


def record(t):
    z=combine(t);p=z['p'].mean(0);field,r=records(t)
    q=sheets()[t];x=r['value'][z['ix']]
    logs=[]
    for past,j in batches(z):
        if z['phase'][j[0]]==0:continue
        at=int(z['end'][past].max())
        assert at<z['times'][j].min()and q['through']<z['times'][j].min()
        d=update(p[past],z['y'][past],x[past],p[j],x[j],q['ids'])
        logs.append(d|dict(index=j,through=np.full(len(j),at,int)))
    h={k:np.concatenate([u[k]for u in logs])for k in logs[0]}
    a=subset_(z,h['index'])
    np.testing.assert_array_equal(a['ids'],prior(t,TRAIN)['ids'])
    assert np.all(h['through']<a['times'])
    return h|dict(ids=a['ids'],**pay(a,h['shift']))


def report(t,u,h):
    for j,v in enumerate(u['ids']):
        net=h['net'][:,j];mask=h['active'][:,j]
        yield dict(task=t,q=j,kind=v['kind'],a=v['a'],b=v['b'],terms=' '.join(v['terms']),
             weights=' '.join(map(str,v['sign'])),available=int(h['hit'][:,j].sum()),
             signal=int((h['signal'][:,j]!=0).sum()),used=int(mask.sum()),
             average=float(h['beta'][:,j].mean()),gain=float(h['brier'][:,j].sum()),
             fixed=float(np.maximum(net,0.).sum()),spoiled=float(-np.minimum(net,0.).sum()))


@lru_cache(1)
def forward():
    cfg=config()|dict(menu=sha(SHEET))
    tic=monotonic()
    if not ARCHIVE.exists():
        logs=[];files={}
        for t,d in sheets().items():
            f=STUDY/(t+'.json');a=f.with_suffix('.npz')
            if not f.exists():
                h=record(t)
                write_file(a,h)
                publish(f,dict(cfg=cfg,data=sha(a),report=list(report(t,d,h))))
            r=read(f)
            assert r['cfg']==cfg and r['data']==sha(a)
            files[t]=sha(f)
            logs.extend(r['report'])
            print(utc(),t,len(r['report']),round(monotonic()-tic,1),flush=True)
        publish(ARCHIVE,dict(cfg=cfg,files=files,report=table(ARCHIVE.with_suffix('.csv'),logs),
                   seconds=monotonic()-tic,utc=utc()))
    a=read(ARCHIVE)
    assert a['cfg']==cfg and a['report']==sha(ARCHIVE.with_suffix('.csv'))
    return a


@lru_cache(7)
def past(t):
    f=STUDY/(t+'.json');a=f.with_suffix('.npz')
    assert sha(f)==forward()['files'][t]
    q=read(f)
    assert q['cfg']==forward()['cfg']and q['data']==sha(a)
    with np.load(a,allow_pickle=False)as x:return dict(x)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=('sheet','prices'))
    if p.parse_args().stage=='sheet':sheets()
    else:forward()
