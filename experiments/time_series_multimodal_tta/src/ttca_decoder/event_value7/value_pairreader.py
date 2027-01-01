"""Compare schedules, topic selection, wording and abstention with one shared correction on each pair."""
from value_pairorders import (MODEL,CONFIG,MAIN,HYPOTHESES,AUTO,ATLAS,CLOCK,ASK,NEWEST,DENSE,CONDITIONAL,
        POOL,FACT,FLIP,HIDE,UPDATED,BLIND,REVERSE,CUE,TASKS,SEED,SEEDS,sha,Path,read,digest,utc,np,
        ArgumentParser,monotonic,publish,Counter,lru_cache,table,prior,PRIOR,PRIMARY,CLOUD,ROUTES,
        base,PHASES,CLOSE,PARENT,PORTFOLIO,SPECIALIST,STANDARD,UNLIMITED,MATCH,ADDITIONS,SAME,TRY,
        REFERENCE,CONTROLS,LOCKED,SHARED,ASSIGNED,note,orders,FORCED,AUTOMATED,BEGIN,REVISED)
from value_pairpolicy import (answer,context,stamp,FRESH,STALE,NOW,DELAYED,DELAYS,save_npz,
         passage,correct,strict,absent,posterior,TOL,specification)
from value_trials import mark,freeze,result,pick,review_calibration
from value_pressreader import deliver,equality
import value_pairpolicy,value_pairorders,value_trials,value_pressreader

TRIAL='pairreader'
RECEIPTS=MODEL/'reports'
TIME='_time'
OPEN='_open'
LAST='_stale'
NEW='_current'
SLOW='_late'
CHECKS=(PORTFOLIO,STANDARD,MATCH,SPECIALIST,SAME,TRY,FORCED,AUTOMATED)
PAIRS=((PORTFOLIO,MATCH),(SPECIALIST,SAME))
FACTOR=('joint','robot')
SWAPS=((FACT,HIDE),(FACT,FLIP),(UPDATED,BLIND),(UPDATED,REVERSE),(MAIN,FACT+CUE),(MAIN,UPDATED))
ADVICE=(REFERENCE,*CONTROLS,REFERENCE+TIME,REFERENCE+OPEN,REFERENCE+LAST,REFERENCE+NEW,PRIMARY+'_'+FORCED,
        PRIMARY+'_'+BEGIN,PRIMARY+'_'+REVISED)


def effects():
    main=[','.join(ADVICE),','.join(PRIMARY+'_'+k for k in (SPECIALIST,SAME,STANDARD,TRY,SPECIALIST+OPEN)),
          ','.join(PRIOR+'_'+k for k in (PORTFOLIO,STANDARD,MATCH))+','+PRIOR,
          ','.join(PRIMARY+'_'+k+SLOW for k in (PORTFOLIO,STANDARD,MATCH))+','+PRIMARY]
    for group in FACTOR:
        prefix=PRIMARY+'_'+group+'_'+SHARED+'_'
        main.extend(prefix+x+','+prefix+y for x,y in SWAPS)
    return main


def response(b,view,idx,pool):
    if not pool:return passage(b['d'][view],idx)
    v=b['d'][view]
    step=np.zeros((len(idx),v.shape[1]))
    np.add.at(step,b['pos'],v*b['weight'][:,None])
    return step


def initialize(t,s,active,rows,sections,h,design):
    if not sections or not active:
        assert not active
        return {}
    b=context(t,s,design);assets={}
    assert np.array_equal(b['ix'],np.arange(len(b['ix'])))
    for j,g in enumerate(sections):
        required={a for a in active if rows[a]['section']==j}
        if not required:continue
        by_arm=answer(t,b,g['group'],h['vec'][j])
        for n in required:
            arm=rows[n]['arm'];idx=by_arm[arm];found=idx>=0;all_=arm==POOL
            identity=np.full(len(idx),-1,int)
            if all_:identity[found]=-2
            else:identity[found]=b['doc'][idx[found]]
            count=b['count']if all_ else found.astype(int)
            def feature(k):return response(b,k,idx,all_)
            fields={'':(feature(g['view']),g['scale'])}
            if design==NOW:
                for suffix,v in ((LAST,STALE),(NEW,FRESH),(TIME,CLOCK)):
                    fields[suffix]=(feature(v),g['check'][v])
            assets[n]=dict(variants=fields,hit=found,doc=identity,total=count,section=j,multi=b['count']>1)
    assert set(assets)==active
    return assets


def observed(z,scheduled,assets,version=''):
    n=len(scheduled);shape=(n,z['p'].shape[-1])
    meta=dict(hit=np.zeros(n,bool),doc=np.full(n,-1,int),total=np.zeros(n,int),
              multi=np.zeros(n,bool),section=np.full(n,-1,int))
    x=np.zeros(shape);a=np.zeros((n,2))
    for j in np.unique(scheduled[scheduled>=0]):
        keep=scheduled==j;r=assets[j]
        for k in ('hit','doc','total','multi'):meta[k][keep]=r[k][keep]
        meta['section'][keep]=r['section']
        delta,alpha=r['variants'][version]
        x[keep]=delta[keep];a[keep]=alpha
    assert np.array_equal(meta['total']>0,meta['hit'])
    assert np.all(~meta['hit']|(scheduled>=0))
    return meta,x,a


def summarize(t,route,k,rows,z,q,r,out):
    edited=(out['step']>0.).any(0)
    asked=q>=0;seen=r['hit'];moves=(z['pred']!=out['pred']).any(0)
    assert np.all(~edited|seen) and np.all(~moves|edited)
    return dict(task=t,prior=route,arm=k,n=len(q),search=int(asked.sum()),hits=int(seen.sum()),
         by_agent=int(sum(rows[i]['arm']in ATLAS for i in q[asked])),skip=int((~asked).sum()),
         missing=int((asked&~seen).sum()),choices=int(r['multi'].sum()),pairs=int(r['total'].sum()),
         readings=int(2*r['total'].sum()),
         preserved=int((seen&~edited).sum()),adjusted=int(edited.sum()),changes=int(moves.sum()))


def compare():
    for a,b in PAIRS:yield a,b
    for g in FACTOR:
        prefix=g+'_'+SHARED+'_'
        for a,b in SWAPS+((MAIN,ASK),(FACT,ASK),(MAIN,DENSE),(MAIN,CONDITIONAL),(MAIN,NEWEST)):
            yield prefix+a,prefix+b


def forecast(t,s):
    rows,sections,h=prior(t);requests={r:orders(t,s,r)for r in ROUTES}
    active={j for group in requests.values()for q in group.values()for j in q if j>=0}
    assets={lag:initialize(t,s,active,rows,sections,h,lag)for lag in DELAYS}
    suite={};report=[];proof=[];record={}
    for r in ROUTES:
        z=base(t,s,r);suite[r]=absent(z);strict(z,suite[r]);info={}
        for k,q in requests[r].items():
            versions=('',TIME,OPEN,LAST,NEW,SLOW)if k in CHECKS else ('',)
            name=r+'_'+k
            for suffix in versions:
                lag=DELAYED if suffix==SLOW else NOW
                field=''if suffix in (SLOW,OPEN)else suffix
                meta,x,a=observed(z,q,assets[lag],field)
                if suffix==OPEN:a=np.ones_like(a)
                assert name+suffix not in suite
                u=deliver(z,q,meta,x,a)
                report.append(summarize(t,r,k+suffix,rows,z,q,meta,u))
                suite[name+suffix]=u
                info[k+suffix]=meta
                if suffix in ('',SLOW):
                    for v in ('doc','section','total','multi'):record[name+suffix+'__'+v]=meta[v]
        for l,m in compare():
            for suffix in (('',TIME,OPEN,LAST,NEW,SLOW)if l in CHECKS and m in CHECKS else ('',)):
                x,y=suite[r+'_'+l+suffix],suite[r+'_'+m+suffix]
                diff=equality(x,y,info[l+suffix],info[m+suffix])
                proof.append(dict(task=t,prior=r,left=l+suffix,right=m+suffix,**diff))
    f=RECEIPTS/s/(t+'.json');dest=f.with_suffix('.npz')
    if dest.is_file():
        with np.load(dest,allow_pickle=False)as old:
            for k,v in record.items():np.testing.assert_array_equal(old[k],v)
    else:save_npz(dest,**record)
    data=dict(rows=report,proof=proof,files=sha(dest))
    if f.exists():assert read(f)==data
    else:publish(f,data)
    return suite


def config(s):
    return dict(stage=s,orders=sha(note(s)),reader=specification(s),script=sha(Path(__file__)),
        seed=SEED,seeds=list(SEEDS),comparison=effects(),treatment=REFERENCE,training=sha(CONFIG),
        lag=sha(stamp(s,DELAYED)),policy=[sha(Path(m.__file__))for m in
                (value_pairorders,value_pairpolicy,value_pressreader,value_trials)])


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
