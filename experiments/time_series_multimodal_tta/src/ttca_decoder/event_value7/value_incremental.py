"""Train a next-release likelihood on measured, historical reports. Decisions always use out-of-time readings."""
from value_dispatch import (DESK,MARKER,by_task,library,SEED,SEEDS,OUT,Path,np,read,sha,digest,publish,
         monotonic,utc,table,TASKS,PARTS,save_npz,batch,ArgumentParser,lru_cache,Counter,defaultdict)
from value_horizon import (evaluate,MIN,REG,SETUP,SPEC,limit,before,phases,training,source_free,BASE,
          metrics,posterior,condition,revision,absent,strict)
from value_schemas import basis
from value_changes import inputs,center
import value_horizon,value_last,value_changes

FOLDER=DESK/'regression'
MODES=('direction','innovation','overlap','pool')


def matrix(x,names):
    return np.asarray([[row.get(name,np.nan) for name in names]for row in x],float)


def collect(t,stage,source):
    at=limit(t,stage)
    examples=[]
    for task in read(SETUP)['eligible']:
        if SPEC[task]['classes']!=SPEC[t]['classes']:continue
        used=set()
        for part in (('fit',)if stage=='fit'else phases(stage)):
            assert part in ('fit','cal')
            z=batch(task,part)
            if np.min(z['end'])>=at:continue
            bank=by_task(task,part)
            if source not in bank:continue
            documents=bank[source]
            matured=np.flatnonzero((z['end']<at)&(documents['when']>0))
            if not len(matured):continue
            truth=training(task)
            for i in matured:
                doc=documents['document'][i]
                if doc in used:continue
                used.add(doc)
                assert documents['when'][i]<z['times'][i]<z['end'][i]<at
                examples.append((documents['x'][i],z['p'][:,i].mean(0),truth[z['ix'][i]],
                                 str(z['ids'][i]),int(z['end'][i]),str(doc)))
    if len(examples)<MIN:return None
    x,p,y,uid,ends,docs=zip(*examples)
    assert len(uid)==len(set(uid))
    counts=Counter(k for row in x for k in row)
    names=sorted(k for k,n in counts.items()if n>=MIN)
    if not names:return None
    readers=matrix(x,names)
    visible=np.isfinite(readers).any(1)
    if int(visible.sum())<MIN:return None
    metadata=dict(ids=digest(list(uid)),documents=digest(list(docs)),n=int(visible.sum()),fields=names,
                  latest=max(ends),earliest=int(at))
    train=dict(x=np.repeat(readers[visible,None,:],2,1),p=np.stack(p)[visible],y=np.asarray(y)[visible])
    return metadata,train


def prior_views(values,clocks,availability):
    j=np.searchsorted(clocks,clocks,side='left')-1
    x=np.where((j>=0)[:,None],values[j.clip(min=0)],np.nan)
    seen=np.where(j>=0,availability[j.clip(min=0)],0)
    return x,seen


def conditional(train,test):
    # How surprising is the new report given the base forecast? This projection is trained exclusively
    # on matured histories. It is not the probability assigned by the previous day's report.
    x,u=inputs(train['x'],np.concatenate((test['x'],test['x'][:,::-1]),0),'new')
    a=basis(train['p'])
    b=basis(test['p'])
    theta=np.linalg.solve(a.T@a+np.diag([0.]+[2.]*(a.shape[1]-1)),a.T@x)
    support=np.bincount(train['y'],minlength=train['p'].shape[-1])+1.
    q=np.broadcast_to(support/support.sum(),train['p'].shape)
    block=value_changes.fit(x,train['y'],q,REG)
    residual=value_changes.fit(x,train['y'],train['p'],REG)
    split=lambda v:np.stack(np.split(v,2),1)
    direct=split(center(u@block))
    predictable=center(b@theta@block)
    delta=split(center(u@residual))-center(b@theta@residual)[:,None]
    return dict(direction=direct,innovation=delta,forecast=value_horizon.softmax(np.log(q[0])+direct,axis=-1),
                reference=q[0],expected=predictable,overlap=direct-predictable[:,None])


def generate(t,stage,source):
    z=batch(t,stage)
    raw=by_task(t,stage).get(source)
    if raw is None:return None
    sample=collect(t,stage,source)
    if sample is None:return None
    meta,train=sample
    x=matrix(raw['x'],meta['fields'])
    old,last=prior_views(x,z['times'],raw['when'])
    sl=slice(before(t,stage),None)
    test=dict(x=np.stack((old,x),axis=1)[sl],p=z['p'][:,sl].mean(0),id=z['ids'][sl])
    seen=np.isfinite(test['x']).any(-1)
    stamps=np.stack([last,raw['when']],1)[sl]
    assert (stamps<z['times'][sl,None]).all() and not np.any(seen&(stamps==0))
    pred=conditional(train,test)
    out=dict(**pred,seen=seen,ids=test['id'],doc=raw['document'][sl],times=stamps,clock=z['times'][sl])
    return meta,out


def flag(stage):return FOLDER/stage/'complete.json'


def contract(stage):
    return dict(source=sha(MARKER),prefix=stage,learning=sha(Path(value_changes.__file__)),
        methods=[sha(Path(v.__file__))for v in (value_horizon,value_last)],code=sha(Path(__file__)),
        history=sha(SETUP),seed=SEED,seeds=list(SEEDS),threshold=MIN,reg=REG)


def run(stage):
    start=monotonic()
    dest=flag(stage)
    cfg=contract(stage)
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    tasks={}
    for t in TASKS:
        out={}
        # Fit only previously encountered topics. Never introduce a topic because of future availability.
        sources=sorted(by_task(t,'fit'))
        for source in sources:
            rec=generate(t,stage,source)
            if rec is None:continue
            info,payload=rec
            path=dest.parent/t/(digest(source)[:16]+'.npz')
            out[source]=dict(**info,file=path.name,signature=save_npz(path,**payload))
        tasks[t]=out
        print(utc(),stage,t,len(out),round(monotonic()-start,2))
    publish(dest,dict(spec=cfg,by_task=tasks,seconds=monotonic()-start,utc=utc()))


@lru_cache(36)
def ledger(t,stage):
    path=flag(stage)
    meta=read(path)
    assert meta['spec']==contract(stage)
    out={}
    z=batch(t,stage)
    for name,row in meta['by_task'][t].items():
        f=path.parent/t/row['file']
        assert row['latest']<row['earliest'] and sha(f)==row['signature']
        with np.load(f,allow_pickle=False)as pack:values=dict(pack)
        np.testing.assert_array_equal(values['ids'],z['ids'][before(t,stage):])
        out[name]=values
    return out


def grounded(t,stage,documents,passages):
    """A reader may use an instrument only if this very article and this exact passage were opened."""
    bank=ledger(t,stage)
    z=source_free(t,stage,BASE)
    k=z['p'].shape[-1]
    shape=documents.shape
    assert len(shape)==2 and shape==passages.shape and shape[0]==len(z['ids'])
    matched=np.zeros(shape,bool)
    names=np.full(shape,'',dtype='<U100')
    fields=('direction','innovation','overlap','forecast')
    answers={field:np.zeros(shape+(2,k))for field in fields}
    answers.update(expected=np.zeros(shape+(k,)),reference=np.zeros(shape+(k,)),prior=np.zeros(shape,bool))
    facts=library()['facts']
    for key,row in bank.items():
        i,j=np.where((documents==row['doc'][:,None])&row['seen'][:,1,None])
        assert not matched[i,j].any()
        for u,v in zip(i,j):
            fact=facts[documents[u,v]]
            assert fact['source']==key and fact['text']==passages[u,v]
        matched[i,j]=True;names[i,j]=key
        for field in fields:answers[field][i,j]=row[field][i,::-1]
        answers['expected'][i,j]=row['expected'][i]
        answers['reference'][i,j]=row['reference']
        answers['prior'][i,j]=row['seen'][i,0]&(row['times'][i,0]<row['times'][i,1])
    return dict(**answers,matched=matched,source=names)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=PARTS)
    run(parser.parse_args().stage)
