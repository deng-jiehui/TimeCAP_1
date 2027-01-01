"""Read the reserved publications only. Verify identical reports produce identical forecast increments."""
from value_pressorders import (HOME,CONFIG,MAIN,HYPOTHESES,AUTO,ATLAS,HEAD,BODY,WHEN,ASK,NEWEST,LEARN,POOL,
        FACT,FLIP,HIDE,UPDATED,BLIND,REVERSE,CUE,TASKS,SEED,SEEDS,sha,Path,read,digest,utc,np,TESTS,
        ArgumentParser,monotonic,publish,Counter,lru_cache,table,prior,PRIOR,PRIMARY,CLOUD,ROUTES,
        base,PHASES,CLOSE,PORTFOLIO,SPECIALIST,STANDARD,UNLIMITED,MATCH,ADDITIONS,SAME,TRY,
        REFERENCE,CONTROLS,LOCKED,SHARED,ASSIGNED,note,orders)
from value_presspolicy import (context,answers,passage,correct,multiplier,folder,strict,absent,
      posterior,TOL,save_npz)
from value_trials import mark,freeze,result,pick,review_calibration
import value_presspolicy,value_pressorders,value_trials

TRIAL='pressreader'
RECEIPTS=HOME/'reports'
TIME='_time'
OPEN='_open'
CHECKS=(PORTFOLIO,STANDARD,MATCH,SPECIALIST,SAME,TRY)
PAIRS=((PORTFOLIO,MATCH),(SPECIALIST,SAME))
ADVICE=(REFERENCE,PRIMARY+'_'+STANDARD,PRIMARY+'_'+MATCH,PRIMARY+'_'+ADDITIONS,PRIMARY,PRIOR,
        PRIMARY+'_'+UNLIMITED,REFERENCE+TIME,REFERENCE+OPEN)
FACTOR=('joint','robot')
SWAPS=((FACT,HIDE),(FACT,FLIP),(UPDATED,BLIND),(UPDATED,REVERSE),(MAIN,FACT+CUE),(MAIN,UPDATED))


def effects():
    main=[','.join(ADVICE),','.join(PRIMARY+'_'+k for k in (SPECIALIST,SAME,STANDARD,TRY,SPECIALIST+OPEN)),
          ','.join(PRIOR+'_'+k for k in (PORTFOLIO,STANDARD,MATCH))+','+PRIOR]
    for group in FACTOR:
        prefix=PRIMARY+'_'+group+'_'+SHARED+'_'
        main.extend(prefix+x+','+prefix+y for x,y in SWAPS)
    return main


def initialize(t,s,active,rows,sections,h):
    if not sections:
        assert not active
        return {}
    assets={}
    for j,g in enumerate(sections):
        required={a for a in active if rows[a]['section']==j}
        if not required:continue
        b=context(t,s,g['source']);v=g['view']
        assert np.array_equal(b['ix'],np.arange(len(b['ix'])))
        by_arm=answers(b,v,h['vec'][j])
        for n in required:
            arm=rows[n]['arm'];idx=by_arm[arm]
            found=idx>=0
            all_=arm==POOL
            def feature(k):return b['d'][k+'_set']if all_ else passage(b['d'][k],idx)
            identity=np.full(len(idx),-1,int)
            if all_:identity[found]=-2
            else:identity[found]=b['owner'][idx[found]]
            amount=b['count']if all_ else found.astype(int)
            assets[n]=dict(step=feature(v),time=feature(WHEN),alpha=h['alpha'][j],clock=g['clock'],
                hit=found,doc=identity,total=amount,section=j,multi=b['count']>1)
    assert set(assets)==active
    return assets


def observed(z,scheduled,assets):
    n=len(scheduled);shape=(n,z['p'].shape[-1])
    meta=dict(hit=np.zeros(n,bool),doc=np.full(n,-1,int),total=np.zeros(n,int),
              multi=np.zeros(n,bool),section=np.full(n,-1,int))
    x=np.zeros(shape);w=np.zeros(shape);a=np.zeros((n,2));b=np.zeros((n,2))
    for j in np.unique(scheduled[scheduled>=0]):
        keep=scheduled==j;r=assets[j]
        for k in ('hit','doc','total','multi'):meta[k][keep]=r[k][keep]
        meta['section'][keep]=r['section']
        x[keep]=r['step'][keep];w[keep]=r['time'][keep]
        a[keep]=r['alpha'];b[keep]=r['clock']
    assert np.array_equal(meta['total']>0,meta['hit'])
    assert np.all(~meta['hit']|(scheduled>=0))
    return meta,x,w,a,b


def deliver(z,q,meta,x,a):
    p=z['p'];prior=p.mean(0)
    direction=x[np.arange(len(x)),prior.argmax(1)]
    coef=np.where(direction>0.,a[:,1],np.where(direction<0.,a[:,0],0.))
    keep=(coef<=0.)|(np.max(np.abs(x),axis=1)<=TOL)
    assert np.all(keep[~meta['hit']])and not np.any(x[~meta['hit']])
    prob=correct(p,x,coef)
    def rep(u):return np.broadcast_to(u,z['pred'].shape).copy()
    out=dict(p=prob,pred=posterior(z,prob),request=rep(q),asked=rep(q>=0),observed=rep(meta['hit']),
             step=np.max(abs(prob-p),axis=-1))
    strict(z,out)
    return out


def equality(x,y,a,b):
    for k in ('section','hit','multi'):np.testing.assert_array_equal(a[k],b[k])
    same=a['doc']==b['doc']
    np.testing.assert_array_equal(x['p'][:,same],y['p'][:,same])
    np.testing.assert_array_equal(x['pred'][:,same],y['pred'][:,same])
    return dict(swaps=int((~same).sum()),probability=int((x['p']!=y['p']).any((0,2)).sum()),
                decisions=int((x['pred']!=y['pred']).any(0).sum()))


def summarize(t,route,k,rows,z,q,r,out):
    edited=(out['step']>0.).any(0)
    asked=q>=0;seen=r['hit'];moves=(z['pred']!=out['pred']).any(0)
    assert np.all(~edited|seen) and np.all(~moves|edited)
    return dict(task=t,prior=route,arm=k,n=len(q),search=int(asked.sum()),hits=int(seen.sum()),
         by_agent=int(sum(rows[i]['arm']in ATLAS for i in q[asked])),skip=int((~asked).sum()),
         missing=int((asked&~seen).sum()),choices=int(r['multi'].sum()),documents=int(r['total'].sum()),
         preserved=int((seen&~edited).sum()),adjusted=int(edited.sum()),changes=int(moves.sum()))


def compare():
    for a,b in PAIRS:yield a,b
    for g in FACTOR:
        prefix=g+'_'+SHARED+'_'
        for a,b in SWAPS+((MAIN,ASK),(FACT,ASK),(MAIN,LEARN),(MAIN,NEWEST)):
            yield prefix+a,prefix+b


def forecast(t,s):
    rows,sections,h=prior(t);requests={r:orders(t,s,r)for r in ROUTES}
    active={j for group in requests.values()for q in group.values()for j in q if j>=0}
    assets=initialize(t,s,active,rows,sections,h)
    suite={};report=[];proof=[];record={}
    for r in ROUTES:
        z=base(t,s,r);suite[r]=absent(z);strict(z,suite[r]);info={}
        for k,q in requests[r].items():
            meta,x,w,a,b=observed(z,q,assets)
            versions={'':(x,a)}
            if k in CHECKS:versions.update({TIME:(w,b),OPEN:(x,np.ones_like(a))})
            name=r+'_'+k;info[k]=meta
            for suffix,(delta,alpha)in versions.items():
                assert name+suffix not in suite
                u=deliver(z,q,meta,delta,alpha)
                report.append(summarize(t,r,k+suffix,rows,z,q,meta,u))
                suite[name+suffix]=u
            for v in ('doc','section','total','multi'):record[name+'__'+v]=meta[v]
        for l,m in compare():
            for suffix in (('',TIME,OPEN)if l in CHECKS and m in CHECKS else ('',)):
                x,y=suite[r+'_'+l+suffix],suite[r+'_'+m+suffix]
                diff=equality(x,y,info[l],info[m])
                proof.append(dict(task=t,prior=r,left=l+suffix,right=m+suffix,**diff))
    f=RECEIPTS/s/(t+'.json');dest=f.with_suffix('.npz')
    if dest.is_file():
        with np.load(dest,allow_pickle=False)as old:
            for k,v in record.items():np.testing.assert_array_equal(old[k],v)
    else:save_npz(dest,**record)
    record=dict(rows=report,proof=proof,files=sha(dest))
    if f.exists():assert read(f)==record
    else:publish(f,record)
    return suite


def config(s):
    return dict(stage=s,orders=sha(note(s)),reader=sha(folder(s)),script=sha(Path(__file__)),
        seed=SEED,seeds=list(SEEDS),comparison=effects(),treatment=REFERENCE,training=sha(CONFIG),
        policy=[sha(Path(m.__file__))for m in (value_pressorders,value_presspolicy,value_trials)])


def run(s):
    tic=monotonic();freeze(TRIAL,s,config(s),forecast,False)
    f=RECEIPTS/s/'complete.json';sig=sha(mark(TRIAL,s))
    if not f.exists():
        rows=[];proof=[];digests={}
        for t in TASKS:
            r=f.parent/(t+'.json');x=read(r)
            assert x['files']==sha(r.with_suffix('.npz'))
            rows+=x['rows'];proof+=x['proof'];digests[t]=sha(r)
        publish(f,dict(trial=sig,summary=table(f.with_suffix('.csv'),rows),info=digests,
            pairs=table(f.parent/'swaps.csv',proof),seconds=monotonic()-tic,utc=utc()))
    d=read(f)
    assert d['trial']==sig and d['summary']==sha(f.with_suffix('.csv'))and d['pairs']==sha(f.parent/'swaps.csv')
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);run(p.parse_args().stage)
