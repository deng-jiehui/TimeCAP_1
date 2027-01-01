"""Move odds between the two precommitted decisions, without changing their combined probability mass."""
from value_challenge import (FOLDER,ORDERS,REGULAR,SEEDS,TASKS,PARTS,SPEC,Path,OUT,CACHE,
       np,sha,digest,read,publish,utc,monotonic,channels,methods,labels,merge,answers,file,
       ArgumentParser,lru_cache,Counter,SEED)
from value_opening import strict,posterior,choose,absent
from value_check import metrics,brier
from value_data import training,table,defaultdict
from scipy.special import expit
import value_challenge

STORE=FOLDER/'directions'
EPS=1.e-12
CAP=np.log(3.)
READING=('observation','novel','joint','support','joint_novel','lead','opposition')
WEIGHTS=(.25,.5,1.)


def options(y):
    """Reversed-order probabilities have already been permuted to the common outcome order."""
    assert y.shape[-3:]==(2,2,3) and (y>=0.).all() and (y<=1.).all()
    np.testing.assert_allclose(y.sum(-1),1.,atol=1.e-6)
    a=y[...,1]-y[...,0]
    interaction=a[...,1]-a[...,0]
    joint=lambda x:np.where(np.min(x,axis=-1)*np.max(x,axis=-1)>0.,
                 np.min(np.abs(x),axis=-1)*np.sign(x.mean(-1)),0.)
    directional=(y[...,1,:2].max(-1)>y[...,1,2])
    mean=a.mean(-2)
    change=mean[...,1]-mean[...,0]
    return dict(observation=mean[...,1],novel=change,joint=joint(a[...,1]),
           support=joint(a[...,1])*directional.all(-1),joint_novel=joint(interaction),
           lead=mean[...,0],opposition=-change)


def scale(p,choice,change):
    """Bound the pairwise odds multiplier. Holding the third class fixed avoids a normalization side effect."""
    n=p.shape[1];i=np.arange(n)
    a,b=choice.T
    assert len(a)==len(b)==n and np.all(a!=b)
    x=p[:,i,a];y=p[:,i,b];s=x+y
    ratio=np.broadcast_to(change,p.shape[:2]).clip(-CAP,CAP)
    use=(abs(ratio)>EPS)&(x>EPS)&(y>EPS)
    logit=np.log(np.maximum(EPS,y))-np.log(np.maximum(EPS,x))
    raised=expit(logit+ratio)*s
    q=p.copy()
    q[:,i,b]=np.where(use,raised,y)
    q[:,i,a]=np.where(use,s-raised,x)
    assert q.min()>=0.
    return q,np.where(use,abs(ratio),0.)


@lru_cache(10)
def panel(t,stage):
    z,names=merge(t,stage,methods(stage))
    c=[names.index(x)for x in channels(stage)]
    views=[]
    pairs=labels(t,z)
    for order in ORDERS:
        d=answers(t,stage,order)
        assert list(d['arms'])==list(channels(stage))
        np.testing.assert_array_equal(z['ids'],d['ids'])
        np.testing.assert_array_equal(d['passages'],z['passage_id'][:,c])
        np.testing.assert_array_equal(d['choice'],pairs)
        views.append(d['answer'])
    scores=np.stack(views,axis=2)
    shifts=options(scores)
    assert all(x.shape==(len(z['ids']),len(c))for x in shifts.values())
    return z,c,pairs,scores,shifts


def exposure(z,sources,issue,schedule=None):
    order=np.broadcast_to(np.asarray(issue,dtype=int),z['pred'].shape)
    assert np.all((order>=0)&(order<len(sources)))
    proposal=np.asarray(sources)[order]
    j=np.arange(order.shape[1])
    tried=(z['status'][j,proposal]!='stop')
    if schedule is not None:tried&=np.broadcast_to(schedule,tried.shape)
    asked,issued,heard=choose(z,proposal,tried)
    return order,asked,issued,heard


def revise(z,sources,pairs,shift,issue,weight,schedule=None,accept=None,version='contemporary'):
    order,asked,issued,heard=exposure(z,sources,issue,schedule)
    value=shift[np.arange(order.shape[1]),order]
    used=np.where(heard,value,0.)
    if version!='contemporary':
        previous=np.searchsorted(z['times'],z['times'],side='left')-1
        old=previous.clip(min=0)
        same=np.all(pairs[old]==pairs,axis=1)
        flipped=np.all(pairs[old]==pairs[:,::-1],axis=1)
        common=(previous>=0)&(same|flipped)&heard&heard[:,old]
        lag=np.where(flipped,-used[:,old],used[:,old])
        if version=='paired':used=np.where(common,used,0.)
        elif version=='lag':used=np.where(common,lag,0.)
        else:raise ValueError(version)
    if accept is not None:used=np.where(accept,used,0.)
    q,step=scale(z['p'],pairs,used*weight*CAP)
    record=dict(p=q,pred=posterior(z,q),asked=asked,request=issued,observed=heard,step=step)
    strict(z,record)
    return record


def signature(stage):
    return dict(answers={k:sha(file(stage,k))for k in ORDERS},code=sha(Path(__file__)),cap=CAP,
                 strengths=list(WEIGHTS),compiler=sha(Path(value_challenge.__file__)),seeds=list(SEEDS))


def diagnose(stage):
    assert stage in ('fit','cal')
    tick=monotonic()
    cfg=signature(stage)
    dest=STORE/stage/'measures.json'
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    items=[];sums=defaultdict(list)
    for t in TASKS:
        z,col,choice,y,shifts=panel(t,stage)
        truth=training(t)[z['ix']]
        ref=metrics(z,truth,z['pred'],z['p'])
        for j,k in enumerate(channels(stage)):
            actual=z['doc'][:,col[j]]!=''
            over=y[:,j,:,1,:].argmax(-1)
            for name in READING:
                for w in WEIGHTS:
                    item=revise(z,col,choice,shifts[name],j,w)
                    active=z['pred']!=item['pred']
                    score=metrics(z,truth,item['pred'],item['p'])
                    r=dict(task=t,proposal=k,reading=name,rate=w,n=len(truth),heard=actual.sum(),
                          agreement=((over[:,0]==over[:,1])&actual).sum(),held=((over==2).all(-1)&actual).sum(),
                          affected=(item['step'][0]>0.).sum(),corrected=(active&(item['pred']==truth)).sum(),
                          worsened=(active&(z['pred']==truth)).sum(),baseline=ref['macro_f1'],**score,
                          gain=score['macro_f1']-ref['macro_f1'],benefit=ref['brier']-score['brier'])
                    sums[k,name,w].append(r);items.append(r)
    results=[]
    for (k,reading,w),rows in sums.items():
        assert len(rows)==len(TASKS)
        avg={field:np.mean([x[field]for x in rows])for field in ('macro_f1','brier','gain','benefit')}
        counts={field:sum(x[field]for x in rows)for field in ('agreement','held','affected','corrected','worsened')}
        results.append(dict(proposal=k,reading=reading,rate=w,**avg,**counts))
    results.sort(key=lambda r:(-r['macro_f1'],r['brier']))
    for k in channels(stage):
        view=[r for r in results if r['proposal']==k]
        m=next(x for x in view if x['reading']=='novel'and x['rate']==.5)
        print(k,*(round(100*m[f],4)for f in ('macro_f1','gain','benefit')),m['corrected'],m['worsened'],
               'agreement',m['agreement'],'keep',m['held'])
    paths={k:table(dest.parent/(k+'.csv'),rows)for k,rows in [('summary',results),('tasks',items)]}
    publish(dest,dict(spec=cfg,outputs=paths,seconds=monotonic()-tick,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('fit','cal'))
    diagnose(p.parse_args().stage)
