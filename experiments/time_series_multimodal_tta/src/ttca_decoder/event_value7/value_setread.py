"""Paired reading of reserved questions. A real zero, a missing return, and a declined update are distinct."""
from value_setorder import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,digest,save_npz,OUT,POINT,WX,GROUP,CONTRACT,PAPER,TYPES,COLUMNS,
    LOCK,get,write_file,TRAIN,CLOSE,EARLY,prior,combine,eligible,subset_,SPEC,ROOT,PLAN,BASELINE,
    infer,pay,ENOUGH,amounts,MAXIMUM,RIDGE,UNIT,TOL,possible,evaluate_actions,choose,price,vote,value,
    POINTS,EFFECTS,key,lookup,identifier,services,mechanical,archive,trajectory,note,load,earlier,
    TRUE,ABSENT,SHIFT,ARMS,INDEX,rows,FIRST,DIRECT,WRITTEN,VERSIONS,material,paired,DONE,SUPPLEMENT,
    HISTORY,FINAL,LEARNED,ALIGNED,extra,merged,align,later,account,starting,PRIMARY,PRIOR,CLOUD,
    BENCH,AUTOREPORT,COMP,ALWAYS,REDACT,DELAY,prediction,strict,absent,result,pick,mark,freeze,
    review_calibration,evaluate,metadata,state,base,stats,training,weights,BOOK,PRIMARY_Q,SEM,MECHANICAL,
    ON_DAY,ON_FILE,ON_TOPIC,EVERY,COMMITTED,LITERAL,SHARED,REF,CONTROL,JOINT,LABELS,STAGES,NO,
    batch_price,pools,reserve,allocation,request,location,reserved)
from value_setorder import run as schedule
from value_check import metrics
from value_sethistory import normalize
import value_setorder,value_incrementcontrol,value_actionloss,value_pressreader,value_trials

TRIAL='setquestions'
LEDGER=ROOT/'decisions'
REPORT=LEDGER/'fit.json'
ALL=(*LABELS,ALWAYS,REDACT,DELAY)
MATCHED=(PRIMARY_Q,ON_TOPIC,ON_DAY,ON_FILE,ALWAYS,REDACT,DELAY)
SAME_SCAN=(PRIMARY_Q,ON_TOPIC,ON_FILE,ALWAYS,REDACT)


def view(t,s,ids):
    z=prior(t,s)
    ix=z['ix'];n=len(ix)
    if t not in eligible():
        assert not ids
        empty=np.empty((n,0))
        return {k:empty for k in POINTS}|dict(x=np.zeros((n,0,z['p'].shape[-1])),seen=empty.astype(bool),
                   supported=empty.astype(bool),times=z['times'])
    key_,old,h=account(t)
    assert ids==key_
    received={k:old[k][ix]for k in POINTS}
    if s==TRAIN:
        np.testing.assert_array_equal(h['ids'],z['ids'])
        x,able=h['shift'],h['hit']
    else:
        assert s in (CLOSE,'review')
        past=combine(t)
        assert max(past['end'])<min(z['times'])
        x,able=infer(past['p'].mean(0),past['y'],old['value'][past['ix']],z['p'].mean(0),received['value'])
    seen=np.isfinite(received['value'])
    assert not np.any(able&~seen)and not np.any(x[~able])
    return received|dict(x=x,seen=seen,supported=able,times=z['times'])


def record(t,k,z,q,g,d):
    p=d['p'];pred=d['pred']
    observed,asked=d['observed'][0],d['asked'][0]
    adopted=(p!=z['p']).any((0,2))
    changed=(pred!=z['pred']).any(0)
    assert not np.any(changed&~adopted)and not np.any(adopted&~observed)
    np.testing.assert_array_equal(asked,q>=0)
    ix=np.flatnonzero(asked);j=q[ix]
    if k==DELAY:
        prev=np.searchsorted(g['times'],g['times'][ix],side='left')-1
        valid=prev>=0
        ix,j=prev[valid],j[valid]
    seen=g['seen'][ix,j]
    supported=g['supported'][ix,j]
    assert observed.sum()==seen.sum()
    saved=int((observed&~adopted).sum())
    return dict(task=t,arm=k,n=len(q),order=int(asked.sum()),unique=len(np.unique(j)),
       scanned=int(g['available'][ix,j].sum()),complete=int(g['complete'][ix,j].sum()),
       matched=int(g['matched'][ix,j].sum()),missing=int((asked&~observed).sum()),
       zero=int((g['value'][ix,j]==0.).sum()),received=int(seen.sum()),insufficient=int((seen&~supported).sum()),
       retained=saved,applied=int(adopted.sum()),changed=int(changed.sum()))


def audit(z,arms,log):
    key_=arms[PRIMARY_Q]
    for k in MATCHED:
        np.testing.assert_array_equal(arms[k]['asked'],key_['asked'])
        np.testing.assert_array_equal(arms[k]['request']<0,key_['request']<0)
    for k in (ALWAYS,REDACT):
        np.testing.assert_array_equal(arms[k]['observed'],key_['observed'])
    assert len(set(log[k]['scanned']for k in SAME_SCAN))==1
    for k in JOINT:np.testing.assert_array_equal(arms[SHARED+k]['asked'],arms[SHARED+PRIMARY_Q]['asked'])
    np.testing.assert_array_equal(z['p'],arms[REDACT]['p'])
    np.testing.assert_array_equal(z['pred'],arms[REDACT]['pred'])
    for k in ALL:
        r=log[k];d=arms[k]
        assert r['received']+r['missing']==r['order']and r['retained']+r['applied']==r['received']
        strict(z,d)


def calculate(t,s):
    ids,r=reserved(t,s)
    g=view(t,s,ids);z=prior(t,s)
    if s==TRAIN:arms={PRIOR:absent(state(t,s)),PRIMARY:absent(z)}
    else:arms=starting(t,s)
    log={}
    for k in ALL:
        q=r[k if k in LABELS else PRIMARY_Q]
        arms[k],x=prediction(z,q,g,r['coefficients'],k)
        log[k]=record(t,k,z,q,g,arms[k])
    audit(z,arms,log)
    return arms,list(log.values())


def comparisons():
    return [','.join([PRIMARY_Q,PRIOR,PRIMARY,MECHANICAL,ON_DAY,ON_FILE,ON_TOPIC,
              ABSENT,SHIFT,FIRST,TRUE+SEM,ALWAYS,EVERY,BENCH]),
              ','.join([TRUE+SEM,FIRST+SEM,ABSENT+SEM]),','.join([FIRST,FIRST+SEM])]


def setup(s):
    cfg=dict(reserved=sha(location(s)),trial=TRIAL,seed=SEED,seeds=list(SEEDS),s=s,script=sha(Path(__file__)),
        model=sha(FINAL),comparisons=comparisons(),steps=[sha(Path(v.__file__))for v in
           (value_setorder,value_actionloss,value_pressreader,value_incrementcontrol,value_trials)])
    if s!=TRAIN:
        cfg.update(basis=metadata(s),old=sha(mark(COMP,s))if mark(COMP,s).exists()else None)
    return cfg


def fit_summary():
    schedule(TRAIN);cfg=setup(TRAIN);tic=monotonic()
    if not REPORT.exists():
        summary=[];counts=[]
        for t in TASKS:
            z=prior(t,TRAIN)
            arms,log=calculate(t,TRAIN)
            y=training(t)[z['ix']]
            counts+=log
            for name,d in arms.items():
                a=stats(y,d['pred'],d['p'])
                acc=(d['pred']==y[None]).astype(float)
                change=(acc-(z['pred']==y[None])).mean(0)
                losses=.5*((d['p']-np.eye(d['p'].shape[-1])[y])**2).sum(-1)
                summary.append(dict(t=t,arm=name,eligible=t in eligible(),n=len(y),
                    f1=float(a[:,0].mean()),kappa=float(a[:,1].mean()),ba=float(a[:,2].mean()),
                    brier=float(losses.mean()),auc=float(a[:,4].mean()),nfix=float(np.maximum(0,change).sum()),
                    nharm=float(-np.minimum(0,change).sum()),queries=int(d['asked'][0].sum())))
            print(utc(),t,len(arms),round(monotonic()-tic,1),flush=True)
        for k in (PRIMARY,PRIOR,*ALL):
            a=[r for r in summary if r['eligible']and r['arm']==k]
            print('fit6',k,*(round(np.mean([r[m]for r in a])*100,4)for m in ('f1','brier')),
               *(round(sum(r[m]for r in a),2)for m in ('nfix','nharm','queries')))
        publish(REPORT,dict(spec=cfg,records=table(REPORT.with_suffix('.csv'),summary),
             counts=table(REPORT.parent/'orders.csv',counts),utc=utc(),seconds=monotonic()-tic))
    d=read(REPORT);assert d['spec']==cfg and d['records']==sha(REPORT.with_suffix('.csv'))
    assert d['counts']==sha(REPORT.parent/'orders.csv')


def forecast(t,s):
    arms,log=calculate(t,s)
    f=LEDGER/s/(t+'.json')
    if not f.exists():publish(f,log)
    assert read(f)==log
    return arms


def run(s):
    if s==TRAIN:fit_summary();return
    if s=='inference':evaluate(TRIAL,'mechanism',comparisons());return
    tic=monotonic()
    schedule(s)
    if s==CLOSE:assert mark(COMP,s).exists()
    cfg=setup(s)
    freeze(TRIAL,s,cfg,forecast,False)
    f=LEDGER/s/'complete.json'
    if not f.exists():
        logs=[r for t in TASKS for r in read(f.parent/(t+'.json'))]
        publish(f,dict(spec=cfg,trial=sha(mark(TRIAL,s)),records=table(f.with_suffix('.csv'),logs),
                 utc=utc(),seconds=monotonic()-tic))
    d=read(f)
    assert d['spec']==cfg and d['trial']==sha(mark(TRIAL,s))and d['records']==sha(f.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(*STAGES,'review','inference'))
    run(p.parse_args().stage)
