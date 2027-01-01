"""Audit second reads using a common first receipt and a separate decision and billing ledger."""
from value_verifyquery import (SEED,SEEDS,TASKS,BASE,OUT,Path,sha,read,publish,table,digest,Counter,np,
    monotonic,utc,lru_cache,ArgumentParser,DEPLOY,SPEC,topics,description,baseline,generated,learned,
    lookup,PROPOSALS,opinions,receipt,leaders,readback,slot,file)
from value_confirmation import (PARENT,posterior,revise,strict,freeze,mark,pick,result,review_calibration)
import value_verifyquery,value_confirmation

TRIAL='follow'
TARGET=BASE/'records'
ORDER=('semantic','language','blind')
VARIANTS=('exact','headline','subject',*PROPOSALS)


def distinct(rows,first,other):
    valid=(first>=0)&(other>=0)
    for field in ('issuer','key','body'):
        valid&=rows[field][first]!=rows[field][other]
    return valid


def prepare(t,s):
    z,rows,first,a,active,access,status,data=readback(t,s)
    orig=access[np.arange(len(active)),first['request'][0]]
    orig=np.where(first['observed'][0],orig,-1)
    key={tuple(v['key']):j for j,v in enumerate(topics(t,s))}
    assert len(key)==len(topics(t,s))
    topic=np.array([key.get((f,i),-1)for f,i in zip(rows['family'],rows['issuer'])])
    assert np.all((orig>=0)|~active)
    assert (rows['i'][orig[active]]==np.flatnonzero(active)).all()
    return dict(z=z,rows=rows,first=first,a=a,active=active,access=access,status=status,
                data=data,orig=orig,topic=topic,t=t,s=s)


def follow(ctx,ordering,how,rule='common',mode=None,unconditional=False):
    t,s,z,rows,first,a,active,orig=(ctx[k]for k in ('t','s','z','rows','first','a','active','orig'))
    candidates=leaders(t,s,rule,ordering,mode)
    options={}
    for d in candidates:options.setdefault(d['j'],d)
    free=how in PROPOSALS
    preferred=next(iter(options),-1)
    command=how if free else slot(how,max(0,preferred))
    j=ctx['data'][command]
    issued=active&((preferred>=0)|unconditional)
    status=ctx['status'][:,j]
    paid=issued&np.isin(status,('search','empty'))
    pos=np.where(paid,ctx['access'][:,j],-1)
    seen=pos>=0
    assert (rows['i'][pos[seen]]==np.flatnonzero(seen)).all()
    assert (rows['time'][pos[seen]]<z['times'][seen]).all()
    good=distinct(rows,orig,pos)
    observed=np.where(seen,ctx['topic'][pos],-1)
    if how=='exact':assert np.all((observed==preferred)|~seen)
    p=first['p'].copy()
    ok=np.zeros_like(active)
    method=np.full(len(active),'','U16')
    for choice,d in options.items():
        if not free and choice!=preferred:continue
        take=good&(observed==choice)
        if not np.any(take):continue
        b=np.where(take[:,None],rows['domestic'][pos],0.)
        after=revise(z['p'],a,b,take,np.array(d['beta']),d['mode'])
        p[:,take]=after[:,take]
        ok|=take
        method[take]=d['mode']
    np.testing.assert_array_equal(p[:,~ok],first['p'][:,~ok])
    step=np.any(p!=z['p'],axis=-1).astype(float)
    item=dict(first,p=p,pred=posterior(z,p),step=step)
    strict(z,item)
    changes=np.any(p!=first['p'],axis=(0,2))
    moved=np.any(item['pred']!=first['pred'],axis=0)
    record=dict(task=t,ordering=ordering,how=how,criterion=rule,preferred=preferred,mode=mode,
          active=int(active.sum()),proposed=int(issued.sum()),billed=int(paid.sum()),
          blank=int((paid&~seen).sum()),missing=int((issued&~np.isin(status,['stop','search','empty'])).sum()),
          duplicated=int((seen&~good).sum()),unqualified=int((good&~ok).sum()),eligible=int(ok.sum()),
          changed=int(changes.sum()),votes=int(moved.sum()),back=int((changes&(step==0.).all(0)).sum()))
    assert record['billed']==sum(record[k]for k in ('blank','duplicated','unqualified','eligible'))
    info=[dict(i=int(i),id=str(z['ids'][i]),sent=bool(issued[i]),status=str(status[i])if issued[i]else 'pass',
           bill=bool(paid[i]),receipt=int(pos[i]),topic=int(observed[i]),distinct=bool(good[i]),
           qualified=bool(ok[i]),decision=str(method[i]),p_changed=bool(changes[i]),move=bool(moved[i]))
           for i in np.flatnonzero(active)]
    return item,dict(summary=record,steps=info)


def suite(t,s):
    ctx=prepare(t,s)
    out=dict(routine=pick(result(PARENT,t,s),'routine'),first=ctx['first'])
    records={}
    def run(label,*args,**options):
        out[label],records[label]=follow(ctx,*args,**options)
    for order in ORDER:
        for how in VARIANTS:run(order+'_'+how,order,how)
    for criterion in ('independent','proper','decision','fixes'):
        run('auto_'+criterion,'semantic','exact',criterion)
        run('lessons_'+criterion,'language','lessons',criterion)
    for mode in ('complete','confirm','pool','reconsider'):run(mode,'semantic','exact',mode=mode)
    for how in PROPOSALS:run('force_'+how,'language',how,unconditional=True)
    entry=TARGET/s/(t+'.json')
    data=dict(decisions=records,code=sha(Path(__file__)),receipts=sha(file(t,s)),source=sha(mark(PARENT,s)))
    if entry.exists():assert read(entry)==data
    else:publish(entry,data)
    return out


def config(s):
    return dict(source=sha(mark(PARENT,s)),memory=sha(receipt(s)),orders=list(ORDER),actions=list(VARIANTS),
           inputs=[sha(file(t,s))for t in TASKS],billing='first field + steps.bill',seed=SEED,
           code=[sha(Path(m.__file__))for m in (value_verifyquery,value_confirmation)]+[sha(Path(__file__))])


def billing(s):
    rows=[]
    for t in TASKS:
        d=read(TARGET/s/(t+'.json'))
        assert d['receipts']==sha(file(t,s)) and sha(Path(__file__))==d['code']
        first=int(pick(result(TRIAL,t,s),'first')['observed'][0].sum())
        paid=int((pick(result(TRIAL,t,s),'first')['request'][0]>=0).sum())
        for k,v in d['decisions'].items():
            rows.append(dict(arm=k,first_hits=first,first_cost=paid,total=paid+v['summary']['billed'],**v['summary']))
    dest=TARGET/s/'totals.json'
    summary={}
    for method in dict.fromkeys(row['arm']for row in rows):
        summary[method]={field:sum(row[field]for row in rows if row['arm']==method)
            for field in ('total','billed','blank','missing','duplicated','unqualified','eligible','changed','votes','back')}
    if not dest.exists():
        publish(dest,dict(rollup=summary,csv=table(dest.with_suffix('.csv'),rows),marker=sha(mark(TRIAL,s))))
    assert read(dest)['rollup']==summary and read(dest)['marker']==sha(mark(TRIAL,s))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    freeze(TRIAL,s,config(s),suite,restrict=False)
    billing(s)
    if s=='cal':review_calibration(TRIAL)
