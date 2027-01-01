"""Credit from equal-sized different deliveries, unequal deliveries, and identical returned records."""
from value_data import (OUT,TASKS,SEEDS,SEED,SETUP,sha,Path,read,publish,table,monotonic,utc,
      np,training,vote,matrices,ArgumentParser)
from value_trials import result,pick,mark as snapshot
from value_forkaudit import tally
from value_separation import CLOCK,REPS,BLOCKS,time_blocks,evaluator,CLOSE
from value_tworeceipts import (TRIAL,DIRECT,TYPE,PROPOSITION,PROGRAM,COUNTER,PREVIOUS,
        PRIMARY,VERBS,NAMES,exposure,catalog,matches,hypotheses,take,acquired)
import value_tworeceipts,value_separation,value_forkaudit
from itertools import permutations

FOLDER=OUT/'diagnosis'/'packetcredit'
RECEIPT=('identical','different','volume')
HEAD=(PROGRAM,COUNTER,PREVIOUS)
OPTIONS=('aa','am','ma','mm','oa')
EDGES=(('aa','ma'),('am','mm'),('aa','am'),('ma','mm'),('aa','mm'),('aa','oa'))
BASIS=('first_given_agent','first_given_auto','second_given_agent','second_given_auto','full','revised')
LABELS=(*BASIS,'first','second','joint')
METRICS=(*RECEIPT,'total')


def mark(first,second):
    assert first.keys()==second.keys()
    diff=np.any([first[k]!=second[k]for k in ('bill','items')],axis=0)
    other=np.any([first[k]!=second[k]for k in ('a','b')],axis=0)
    assert not (diff&~other).any()
    return np.where(diff,2,other.astype(int))


def groups(a,b,kind):
    assert kind.shape==a.shape[-1:]and a.shape==b.shape and np.all((kind>=0)&(kind<3))
    # Replace complete date rows, not just labels for seeds on which the action helped.
    replacements=(np.arange(8)[:,None]&(1<<kind)[None])>0
    return np.where(replacements[:,None,:],a[None],b[None])


def attribution(s):
    assert s.shape[-1]==8
    result=np.zeros((*s.shape[:-1],4),float)
    for path in permutations(range(3)):
        x=0
        for g in path:
            y=x|(1<<g);result[...,g]+=(s[...,y]-s[...,x])/6.;x=y
    result[...,3]=s[...,7]-s[...,0]
    np.testing.assert_allclose(result[...,:3].sum(-1),result[...,3],atol=1.e-12)
    return result


def schedule(t,method,label,d):
    ref,arms,amount=exposure(t,CLOSE)
    np.testing.assert_array_equal(ref['ids'],d['ids'])
    h={NAMES[k]:matches(t,CLOSE,k,label,ref,arms,amount)for k in HEAD}
    _,docs=hypotheses(method,t,CLOSE)
    info={}
    for a in OPTIONS:
        item=pick(d,label+'_'+a)
        heard=item['observed'][0]
        ids=take(docs['document'],item['request'][0])
        prim=h[a[0]]
        ok=prim['news']+prim['posts']
        assert np.array_equal(ok>0,prim['proof']!='')
        info[a]=dict(a=prim['proof'],b=np.where(heard,ids,-1),
             bill=ok,items=heard.astype(int),early=prim['call'],late=item['asked'][0])
        assert np.all(ids[heard]>=0)
        for k in ('early','late'):np.testing.assert_array_equal(info[a][k],info['aa'][k])
    return info


def collect(t,method):
    d=result(TRIAL[method],t,CLOSE)
    base=pick(d,PRIMARY);k=base['p'].shape[-1]
    y=training(t)[d['ix']]
    original=vote(base['pred'],k)
    rows=[];panels=[]
    for label in VERBS:
        info=schedule(t,method,label,d)
        cells=[]
        for name,(x,u)in zip(BASIS,EDGES):
            a=info[x];b=info[u];part=mark(a,b)
            if label==VERBS[1]:assert not (part==2).any()
            left=pick(d,label+'_'+x);right=pick(d,label+'_'+u)
            cells.append(groups(left['pred'],right['pred'],part))
            change=(left['pred']!=right['pred']).any(0)
            delta=np.max(abs(left['p']-right['p']),axis=(0,2))>1.e-12
            q,r=vote(left['pred'],k),vote(right['pred'],k)
            used=(a['early']if x[0]!=u[0]else False)|(a['late']if x[1]!=u[1]else False)
            assert not (change&~used).any()and not (delta&~used).any()
            receipt=(a['bill']+b['bill']>0 if x[0]!=u[0]else False)|(
                a['items']+b['items']>0 if x[1]!=u[1]else False)
            for i,term in enumerate(RECEIPT):
                on=part==i
                rows.append(dict(task=t,delivery=label,contrast=name,component=term,n=int(on.sum()),
                    paid=int((used&on).sum()),read=int((receipt&on).sum()),prob=int((on&delta).sum()),
                    any_change=int((on&change).sum()),**tally(q[on],r[on],original[on],y[on])))
        panels.append(np.stack(cells))
    return dict(k=k,y=y,groups=np.stack(panels),dates=d['dates'].tolist()),rows


def score(d,w):
    f=d['groups']
    m,e,s,k,n=f.shape
    assert e==len(EDGES)and s==8 and k==len(SEEDS)
    unique,inv=np.unique(f.reshape(-1,n),axis=0,return_inverse=True)
    vals=matrices(d['y'],unique,d['k'],w)[:,:,0]
    table_=vals[:,inv.reshape(-1)].reshape(len(w),m,e,s,k).mean(-1)
    x=attribution(table_)
    first=.5*(x[:,:,0]+x[:,:,1]);second=.5*(x[:,:,2]+x[:,:,3])
    joint=first+second
    np.testing.assert_allclose(joint[...,3],x[:,:,4,3],atol=1.e-12)
    return np.concatenate([x,np.stack([first,second,joint],axis=2)],axis=2)


def summarize(t,values,block):
    tests=len(VERBS)*len(LABELS)*len(METRICS)
    for i,v in enumerate(VERBS):
        for j,k in enumerate(LABELS):
            for g,a in enumerate(METRICS):
                metric=values[:,i,j,g]
                lo,hi,_=evaluator.bounds(metric)
                left,right,_=evaluator.bounds(metric,tests)
                yield dict(task=t,delivery=v,contrast=k,component=a,block=block,f1=float(metric[0]),
                     lo=lo,hi=hi,adjusted_lo=left,adjusted_hi=right)


def run(method):
    tic=monotonic();p=FOLDER/method/'complete.json'
    cfg=dict(analysis=sha(Path(__file__)),setup=sha(SETUP),seeds=list(SEEDS),seed=SEED,
       source=sha(snapshot(TRIAL[method],CLOSE)),archive=sha(acquired(CLOSE)),method=method,
       code=[sha(Path(m.__file__))for m in (value_tworeceipts,value_separation,value_forkaudit)],
       blocks=list(BLOCKS),replicates=REPS,edges=list(BASIS))
    if p.exists():
        assert read(p)['spec']==cfg
        for k,v in read(p)['files'].items():assert v==sha(p.parent/k)
        return
    rows=[];data={};report=[]
    for t in TASKS:
        data[t],r=collect(t,method);rows.extend(r)
    for block in BLOCKS:
        weights=time_blocks({t:d['dates']for t,d in data.items()},CLOCK,block,REPS)
        total=0.
        for t,d in data.items():
            x=score(d,weights[t])
            report.extend(summarize(t,x,block));total+=x
        total/=len(TASKS)
        report.extend(summarize('equal7',total,block))
        if block==BLOCKS[0]:
            for i,v in enumerate(VERBS):
                for j in range(4,len(LABELS)):
                    print(v,LABELS[j],*(round(100*u,5)for u in total[0,i,j]),flush=True)
    files={n:table(p.parent/n,r)for n,r in [('scores.csv',report),('audit.csv',rows)]}
    publish(p,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('method',choices=list(TRIAL))
    run(p.parse_args().method)
