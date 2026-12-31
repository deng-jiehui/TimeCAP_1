"""Temporal source screens. One origin, two issue times, exactly one reader and one prior."""
from value_last import (TASKS,SEED,SEEDS,MIN,REG,Path,SETUP,OUT,monotonic,utc,read,sha,digest,publish,
       np,save_npz,table,limit,linked,complete,source_free,posterior,revision,condition,phases,batch,
       training,before,fixed_state,ArgumentParser,lru_cache,defaultdict)
from value_windowfeed import index,TYPES,catalog,get
from value_data import SPEC
from value_check import metrics
from value_trials import strict,absent
import value_last,value_changes

HOME=OUT/'catalogue/receipts'
SPLITS=('fit','cal','review')
SCORE=('direction','innovation')
WEIGHTS=(.5,1.)
FORMS=('current','old','differences')
BASE='first'


def subset(t,typ,key,part,positions):
    data=get(t,typ,key)
    if data is None:return None
    z=batch(t,part)
    take=z['ix'][positions]
    np.testing.assert_array_equal(data['ids'][take],z['ids'][positions])
    x=data['values'][take]
    stamps=data['times'][take]
    a=z['times'][positions]
    assert (stamps<=a[:,None]).all()
    ok,changed=complete(x)
    changed&=stamps[:,0]<stamps[:,1]
    return dict(clock=a,x=x,ids=z['ids'][positions],stamp=stamps,y_at=z['end'][positions],
        p=z['p'][:,positions].mean(0),fields=data['terms'],ok=ok,active=changed)


@lru_cache(400)
def history(t,typ,key,stage):
    at=limit(t,stage)
    parts=('fit',) if stage=='fit'else phases(stage)
    arrays=[]
    for u in read(SETUP)['eligible']:
        if SPEC[t]['classes']!=SPEC[u]['classes']:continue
        seen=set()
        for part in parts:
            assert part in ('fit','cal')
            z=batch(u,part)
            ix=np.flatnonzero(z['end']<at)
            if not len(ix):continue
            obj=subset(u,typ,key,part,ix)
            if not obj:continue
            # Repeated clocks cannot masquerade as independent training examples.
            allowed=[]
            for i in np.flatnonzero(obj['ok']):
                tag=tuple(obj['stamp'][i])
                if tag not in seen:
                    seen.add(tag)
                    allowed.append(i)
            if not allowed:continue
            data={k:(v if k=='fields'else v[allowed]) for k,v in obj.items()}
            assert data['y_at'].max()<at
            data['y']=training(u)[z['ix'][ix[allowed]]]
            arrays.append(data)
    if not arrays:return None
    for a in arrays:np.testing.assert_array_equal(a['fields'],arrays[0]['fields'])
    sample={k:np.concatenate([a[k]for a in arrays],axis=0)for k in arrays[0]if k!='fields'}
    assert len(sample['ids'])==len(set(sample['ids'])) and sample['y_at'].max()<at
    if len(sample['ids'])<MIN:return None
    return sample


def estimate(t,typ,key,stage):
    train=history(t,typ,key,stage)
    if train is None:return None
    ix=np.arange(before(t,stage),len(batch(t,stage)['ids']))
    test=subset(t,typ,key,stage,ix)
    assert test['clock'].min()>train['y_at'].max()
    out=linked(train,test)
    values={k:test[k]for k in ('ids','clock','stamp','ok','active')}
    values.update(out)
    metadata=dict(n=len(train['ids']),resolved_by=int(train['y_at'].max()),before=int(test['clock'].min()),
               ids=digest(train['ids'].tolist()))
    return values,metadata


def manifest(typ,stage):return HOME/typ/stage/'complete.json'


def spec(typ,stage):
    return dict(reader=sha(Path(value_last.__file__)),regression=sha(Path(value_changes.__file__)),
                code=sha(Path(__file__)),group=typ,prefix=stage,regularization=REG,min_count=MIN,
                setup=sha(SETUP),inputs=sha(index(typ)),seeds=list(SEEDS))


def run(typ,stage):
    dest=manifest(typ,stage)
    cfg=spec(typ,stage)
    start=monotonic()
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    banks={}
    for t in TASKS:
        banks[t]={}
        for name in sorted(catalog(t,typ)):
            sample=estimate(t,typ,name,stage)
            if sample is None:continue
            payload,info=sample
            path=dest.parent/t/(digest(name)[:16]+'.npz')
            banks[t][name]=dict(**info,file=path.name,hash=save_npz(path,**payload))
        print(utc(),typ,stage,t,len(banks[t]),round(monotonic()-start,1),flush=True)
    publish(dest,dict(spec=cfg,banks=banks,seconds=monotonic()-start,utc=utc()))


@lru_cache(60)
def bank(t,typ,stage):
    mark=manifest(typ,stage)
    book=read(mark)
    assert book['spec']==spec(typ,stage)
    data={}
    for key,rec in book['banks'][t].items():
        path=mark.parent/t/rec['file']
        assert rec['resolved_by']<rec['before'] and sha(path)==rec['hash']
        with np.load(path,allow_pickle=False)as f:v=dict(f)
        assert (v['stamp']<=v['clock'][:,None]).all()
        np.testing.assert_array_equal(v['ids'],fixed_state(t,stage)['ids'])
        data[key]=v
    return data


def choose(z,candidate,score,form,weight=1.):
    out=absent(z)
    if candidate is None:return out
    n=len(z['ids'])
    np.testing.assert_array_equal(candidate['ids'],z['ids'])
    x=candidate[score]
    d=dict(current=x[:,0],old=x[:,1],differences=x[:,0]-x[:,1])[form]
    # Always ask this source if it has a reader. A matched old/new release is required for the audit.
    out['asked'][:]=True;out['request'][:]=0
    out['observed'][:]=candidate['ok']
    available=candidate['active']
    out['step'][:]=available*weight
    out['p']=condition(z['p'],revision(z['p'],d,1.),out['step'])
    out['pred']=posterior(z,out['p'])
    strict(z,out)
    return out


def diagnosis(typ):
    start=monotonic()
    dest=HOME/typ/'report/complete.json'
    contract=dict(stage='cal',inputs=sha(manifest(typ,'cal')),anchor=BASE,weights=list(WEIGHTS),
                  variants=list(SCORE),fields=list(FORMS),code=sha(Path(__file__)))
    if dest.exists():
        assert read(dest)['spec']==contract
        return
    assert not (OUT/'frozen.json').exists()
    items=[];rows=[];base=[];table_=defaultdict(dict)
    for t in TASKS:
        z=source_free(t,'cal',BASE)
        y=training(t)[z['ix']]
        def perf(item):
            v=metrics(z,y,item['pred'],item['p'])
            return np.asarray([v[k]for k in ('macro_f1','auroc','brier')])
        u=perf(z);base.append(u)
        for s,candidate in bank(t,typ,'cal').items():
            for a in SCORE:
                for k in FORMS:
                    for w in WEIGHTS:
                        output=choose(z,candidate,a,k,w)
                        value=perf(output)
                        delta=value-u
                        table_[s,a,k,w][t]=delta
                        new=output['pred']!=z['pred']
                        correct=output['pred']==y
                        items.append(dict(task=t,source=s,mode=a,variant=k,weight=w,f1=value[0],auc=value[1],
                                      brier=value[2],changes=int(new.sum()),fix=int(np.sum(new&correct)),
                                      harm=int(np.sum(new&(z['pred']==y))),delta=delta[0],d_loss=delta[2],
                                      n=len(y),present=int(candidate['ok'].sum()),distinct=int(candidate['active'].sum())))
    for (s,a,k,w),changes in table_.items():
        val=np.stack([changes.get(t,np.zeros(3))for t in TASKS])
        v=np.mean(base,0)+val.mean(0)
        rows.append(dict(source=s,mode=a,variant=k,weight=w,f1=v[0],auc=v[1],brier=v[2],
                  delta=val.mean(0)[0],d_loss=val.mean(0)[2],tasks=len(changes),positive=int((val[:,0]>0).sum())))
    rows.sort(key=lambda r:(-r['f1'],-r['auc']))
    for s in dict.fromkeys(r['source']for r in rows):
        v=next(row for row in rows if row['source']==s)
        print(s,v['mode'],v['variant'],v['weight'],*(round(v[k]*100,4)for k in ('f1','delta','d_loss')))
    reports={k:table(dest.parent/(k+'.csv'),v)for k,v in [('summary',rows),('tasks',items)]}
    publish(dest,dict(spec=contract,reports=reports,base=np.mean(base,0).tolist(),seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('kind',choices=TYPES)
    cli.add_argument('phase',choices=(*SPLITS,'diagnose'))
    args=cli.parse_args()
    if args.phase=='diagnose':diagnosis(args.kind)
    else:run(args.kind,args.phase)
