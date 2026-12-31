"""One common action interpreter. The caller first commits to a query, including the option to abstain."""
from value_incremental import (SEEDS,SEED,TASKS,OUT,Path,read,sha,digest,publish,table,utc,np,before,
      source_free,BASE,condition,revision,posterior,strict,absent,grounded,metrics,training,ledger,
      lru_cache,ArgumentParser,defaultdict,flag,batch,monotonic)
from value_pairsearch import panel,BASE as DEFAULT,manifest,folder
from value_views import SHARED
from value_memory import lookup
from value_experience import header
from value_trials import freeze,review_calibration
import value_incremental,value_last,value_memory

STORE=OUT/'catalogue/agreements'
SCALE=.5
MIX=.125
NUMERIC=('direction','innovation','overlap','pool')
TEXT=('recent','title','document','prior_mean')
VARIANTS=(*NUMERIC,*TEXT)
SOURCES=('joint','experience','facts','constraint')


def merge(t,stage,policies=()):
    z,names=panel(t,stage)
    z=dict(z);names=list(names)
    for method in policies:
        bonus,handles=panel(t,stage,method)
        for key in SHARED:np.testing.assert_array_equal(z[key],bonus[key])
        for k in bonus:
            if k in SHARED:continue
            z[k]=np.concatenate([z[k],bonus[k]],axis=1)
        names+=[method+'_'+k for k in handles]
    start=before(t,stage)
    main={k:v[start:]for k,v in z.items()if k not in SHARED}
    base=source_free(t,stage,BASE)
    np.testing.assert_array_equal(base['ids'],z['ids'][start:])
    return dict(**main,**base),names


def views(t,stage,policies=()):
    z,names=merge(t,stage,policies)
    facts=grounded(t,stage,z['doc'],z['passage_id'])
    assert not np.any(facts['matched']&(z['doc']==''))
    return z,names,facts


def choose(z,proposal,rows=None):
    idx=np.broadcast_to(np.asarray(proposal,dtype=int),z['pred'].shape).copy()
    if rows is not None:idx=np.where(np.broadcast_to(rows,idx.shape),idx,-1)
    row=np.arange(idx.shape[1])
    assert (idx>=-1).all()and (idx<z['doc'].shape[1]).all()
    ask=idx>=0
    issued=np.where(ask&(z['wording'][row,idx.clip(min=0)]!=''),idx,-1)
    received=(issued>=0)&(z['doc'][row,issued.clip(min=0)]!='')
    return ask,issued,received


def direct(z,name,issued,receipts,variant='current',strength=1.):
    j=issued.clip(min=0)
    row=np.arange(j.shape[1])
    valid=(issued>=0)&receipts['matched'][row,j]
    lag=int(variant=='prior')
    if lag:valid&=receipts['prior'][row,j]
    if name=='pool':
        good=receipts['forecast'][row,j,lag] if variant!='proxy'else receipts['reference'][row,j]
        q=(1.-strength)*z['p']+strength*good
        return q,valid
    if variant=='proxy':
        shift=receipts['expected'][row,j] if name=='direction' else np.zeros_like(z['p'])
    else:shift=receipts[name][row,j,lag]
    return condition(z['p'],revision(z['p'],shift,1.),strength),valid


def action(z,proposal,receipts,reader,weight=None,variant='current',rows=None,accept=None,backup=None):
    asked,issued,received=choose(z,proposal,rows)
    if reader=='title':
        assert accept is None and backup is None
        output=header(z,issued)
        output['asked']=asked
        strict(z,output)
        return output
    if reader in NUMERIC:
        if weight is None:weight=.25 if reader=='pool'else 1.
        q,used=direct(z,reader,issued,receipts,variant,weight)
        assert not np.any(used&~received)
        step=used*weight
        if backup is not None:
            # No access to another candidate or passage. Interpret untyped evidence with the same 9B.
            other=action(z,proposal,receipts,backup,rows=rows)
            q=np.where(used[...,None],q,other['p'])
            step=np.where(used,step,other['step'])
    else:
        assert reader in TEXT
        found,hist,now,previous=lookup(z,issued)
        assert np.array_equal(received,found)
        if weight is None:weight=SCALE
        step=found*weight
        if variant=='prior':now=previous
        if variant=='proxy':now=hist
        ratio=dict(recent=hist+MIX*(now-hist),document=now,prior_mean=hist)[reader]
        q=condition(z['p'],revision(z['p'],step[...,None]*ratio,1.))
    if accept is not None:step=np.where(accept,step,0.)
    q=np.where((step>0)[...,None],q,z['p'])
    proposal=dict(p=q,pred=posterior(z,q),asked=asked,request=issued,observed=received,step=step)
    strict(z,proposal)
    return proposal


def proposals(names):
    for j,key in enumerate(names):
        if not key.startswith('joint_'):yield key,j
    if 'joint_2022'in names:
        yield 'joint',np.asarray([names.index('joint_'+str(k))for k in SEEDS])[:,None]


def basis(stage,policies):
    return dict(software=sha(Path(__file__)),inputs=[sha(manifest(stage,p))for p in (DEFAULT,*policies)],
           likelihood=sha(flag(stage)),readers=[sha(Path(m.__file__))for m in (value_incremental,value_memory,value_last)],
           baseline=BASE,scale=SCALE,mix=MIX,methods=list(policies))


def screen(policies):
    """The calibration split remains exploratory, not an acceptance test."""
    begin=monotonic()
    spec=basis('cal',policies)
    file=STORE/('extended'if policies else DEFAULT)/'sensitivity.json'
    if file.exists():
        assert read(file)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    summary=[];results=defaultdict(list);items=[]
    for t in TASKS:
        z,names,facts=views(t,'cal',policies)
        y=training(t)[z['ix']]
        for choice,j in proposals(names):
            if policies and choice in ('target','history','public','initial','different'):continue
            for family in VARIANTS:
                for weight in ((.125,.25,.5) if family=='pool'else (.5,1.)if family in NUMERIC else (None,)):
                    for backup in ([None,'recent']if family in NUMERIC else [None]):
                        a=action(z,j,facts,family,weight,backup=backup)
                        score=metrics(z,y,a['pred'],a['p'])
                        key=choice,family,str(weight),str(backup)
                        active=(a['pred']!=z['pred'])
                        fixes=int(np.sum(active&(a['pred']==y)))
                        harms=int(np.sum(active&(z['pred']==y)))
                        results[key].append([score[k]for k in ('macro_f1','auroc','brier')]+
                                    [np.mean(np.sum(a['step']>0,1)),fixes/len(SEEDS),harms/len(SEEDS)])
                        items.append(dict(task=t,proposal=choice,read=family,weight=str(weight),backup=str(backup),
                                       **score,asked=int(a['asked'].sum()),returned=int(a['observed'].sum()),
                                       applied=int((a['step']>0).sum()),fixes=fixes,harms=harms))
    for (choice,family,w,b),v in results.items():
        assert len(v)==len(TASKS)
        f1,auc,loss,n,fix,wrong=np.mean(v,0)
        summary.append(dict(proposal=choice,read=family,weight=w,backup=b,f1=f1,auroc=auc,brier=loss,
               uses=n*len(v),fixes=fix*len(v),harms=wrong*len(v)))
    summary.sort(key=lambda r:(-r['f1'],-r['auroc']))
    for name in dict.fromkeys(r['proposal']for r in summary):
        top=next(r for r in summary if r['proposal']==name)
        print(name,top['read'],top['weight'],top['backup'],*(round(100*top[k],3)for k in ('f1','auroc','brier')))
    files={k:table(file.parent/(k+'.csv'),rows)for k,rows in [('tasks',items),('summary',summary)]}
    publish(file,dict(spec=spec,files=files,utc=utc(),seconds=monotonic()-begin))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--extended',action='store_true')
    screen(SOURCES if p.parse_args().extended else ())
