"""Paired, per-training-seed actions. The same frozen post-search rule applies to all selection rules."""
from value_actionplan import (np,sha,Path,read,publish,digest,utc,monotonic,ArgumentParser,
       SEED,SEEDS,TASKS,CLOSE,PRIMARY,PRIOR,CLOUD,TRIAL,DESK,ORDER,SELECTION,RAW,FIX,ANONYMOUS,
       PERMUTE,NUMBERS,TRANSFER,PREV,REFUSE,BUY,NOREWARD,EXCLUDE,PREFER,ONE,LEFT,RIGHT,MATCH,
       ARMS,EXACT,orders,prior,PEER,HISTORIC,TRUST,table)
from value_marginanalysis import (TRIAL as ORIGINAL,load,marker,EXTRA,metadata,sources,REDACT,AFFIRM,
        LATE,HOLDBACK,BENCH,AUTOREPORT,freeze,mark,pick,result,strict,starting,evaluate,
        review_calibration,OVERRIDE,prediction)
from value_replydecision import observed
from value_trials import FIELDS
import value_actionplan,value_marginanalysis,value_incrementcontrol,value_trials,value_pressreader

AUDIT=DESK/'experiments'
PAIRED=MATCH+TRANSFER
HIT='both_received'
AUTO_HIT='auto_both_received'
ALWAYS='request_and_force'
APPEND='two_step_trained'
BALANCED='two_step_paired'
EXTEND='two_step_empirical'
COMBINED='two_step_old_auto'
EXTRA_ARMS=(LATE,HOLDBACK,HIT,AUTO_HIT,REDACT,AFFIRM,ALWAYS)
CHAIN={APPEND:(BENCH,SELECTION),BALANCED:(BENCH,PAIRED),EXTEND:(BENCH,TRANSFER),
       COMBINED:(AUTOREPORT,TRANSFER)}
BENCHMARKS=(PRIOR,PRIMARY,CLOUD,BENCH,AUTOREPORT)


def effects():
    peers=tuple(k for k in ARMS if k!=SELECTION)
    return [','.join([SELECTION,*BENCHMARKS,*peers,REDACT,AFFIRM,LATE,ALWAYS]),
            ','.join([APPEND,BENCH,BALANCED,EXTEND,COMBINED]),','.join((HIT,AUTO_HIT)),
            ','.join((LATE,HOLDBACK)),','.join((TRANSFER,PRIMARY,PREV))]


def config():
    return dict(version=sha(Path(__file__)),trial=TRIAL,seed=SEED,seeds=list(SEEDS),
        main=SELECTION,orders=sha(ORDER),old=sha(mark(ORIGINAL,CLOSE)),previous=sources(CLOSE),
        comparisons=effects(),prior=metadata(CLOSE),elapsed=EXTRA,mechanism=list(ARMS),
        data=[[sha(marker(t,k))for k in (0,EXTRA)]for t in TASKS],components=[sha(Path(v.__file__))for v in
         (value_actionplan,value_marginanalysis,value_incrementcontrol,value_pressreader,value_trials)])


def additional(q,g):
    x=q[SELECTION];y=q[PAIRED]
    np.testing.assert_array_equal(x>=0,y>=0)
    common=np.stack([observed(a,g)&observed(b,g)for a,b in zip(x,y,strict=True)])
    # This post-return pair is diagnostic only. All main comparisons include unsuccessful attempts.
    return dict(q)|{LATE:x,HOLDBACK:y,HIT:np.where(common,x,-1),AUTO_HIT:np.where(common,y,-1),
             REDACT:x,AFFIRM:x,ALWAYS:q[REFUSE]}


def propagate(z,request,g,a,version):
    # Each fitted seed may choose a different query. The direction rule was fitted on the
    # original mean prior, so never recompute its reference class with only a single training seed.
    assert request.shape==z['pred'].shape
    data={}
    for h in request:
        tag=h.tobytes()
        if tag not in data:data[tag]=prediction(z,h,g,a,version)[0]
    d={k:np.stack([data[h.tobytes()][k][j]for j,h in enumerate(request)])for k in FIELDS}
    strict(z,d)
    np.testing.assert_array_equal(d['request'],request)
    return d


def counts(t,k,z,d):
    a=d['request'];hit=d['observed'];m=d['step']>0.;flips=d['pred']!=z['pred']
    assert not np.any(flips&~m)
    np.testing.assert_array_equal(a>=0,d['asked'])
    for j,seed in enumerate(SEEDS):
        req=a[j]>=0
        yield dict(task=t,arm=k,seed=seed,n=len(req),requested=int(req.sum()),none=int((~req).sum()),
              missed=int((req&~hit[j]).sum()),returned=int(hit[j].sum()),kept=int((hit[j]&~m[j]).sum()),
              changed=int(m[j].sum()),flips=int(flips[j].sum()),unique=len(np.unique(a[j,req])))


def compare(t,k,d,b):
    for j,seed in enumerate(SEEDS):
        x=d['request'][j];y=b['request'][j]
        yield dict(task=t,arm=k,seed=seed,both=int(((x>=0)&(y>=0)).sum()),
             same=int(((x>=0)&(x==y)).sum()),both_returned=int((d['observed'][j]&b['observed'][j]).sum()),
             queries_only_main=int(((x>=0)&(y<0)).sum()),queries_only_other=int(((y>=0)&(x<0)).sum()),
             p_diff=int((d['p'][j]!=b['p'][j]).any(1).sum()),class_diff=int((d['pred'][j]!=b['pred'][j]).sum()))


def forecast(t,s):
    assert s==CLOSE
    raw,a=orders(t)
    g,late=(load(t,u)for u in (0,EXTRA))
    q=additional(raw,g)
    z=prior(t,s)
    methods=starting(t,s);logs=[];checks=[]
    assert set(methods)==set(BENCHMARKS)
    for k in (*ARMS,*EXTRA_ARMS,*CHAIN):
        parent,req=CHAIN.get(k,(PRIMARY,k))
        base=z|dict(p=methods[parent]['p'],pred=methods[parent]['pred'])
        source=late if k in (LATE,HOLDBACK)else g
        d=propagate(base,q[req],source,a,OVERRIDE if k in (AFFIRM,ALWAYS)else k)
        methods[k]=d
        logs.extend(counts(t,k,base,d))
    prev=result(ORIGINAL,t,s)
    for current,old in ((TRANSFER,PEER),(PREV,HISTORIC),(NOREWARD,TRUST)):
        ref=pick(prev,old)
        for key in FIELDS:np.testing.assert_array_equal(methods[current][key],ref[key])
    for k in (PAIRED,LATE,HOLDBACK,REDACT,AFFIRM,*(MATCH+u for u in EXACT)):
        np.testing.assert_array_equal(methods[SELECTION]['asked'],methods[k]['asked'])
    for k in (REDACT,AFFIRM):
        np.testing.assert_array_equal(methods[SELECTION]['observed'],methods[k]['observed'])
    np.testing.assert_array_equal(methods[REDACT]['p'],z['p'])
    np.testing.assert_array_equal(methods[HIT]['observed'],methods[AUTO_HIT]['observed'])
    for k in (*ARMS,*EXTRA_ARMS):
        if k!=SELECTION:checks.extend(compare(t,k,methods[SELECTION],methods[k]))
    f=AUDIT/(t+'.json')
    rows=dict(counts=logs,paired=checks)
    if f.exists():assert read(f)==rows
    else:publish(f,rows)
    return methods


def run():
    clock=monotonic()
    assert sources(CLOSE)
    freeze(TRIAL,CLOSE,config(),forecast,False)
    f=AUDIT/'complete.json'
    files={t:sha(AUDIT/(t+'.json'))for t in TASKS}
    if not f.exists():
        reports={}
        for name in ('counts','paired'):
            values=[v for t in TASKS for v in read(AUDIT/(t+'.json'))[name]]
            reports[name]=table(AUDIT/(name+'.csv'),values)
        publish(f,dict(source=sha(mark(TRIAL,CLOSE)),files=files,outputs=reports,
              utc=utc(),seconds=monotonic()-clock))
    d=read(f)
    assert d['source']==sha(mark(TRIAL,CLOSE))and files==d['files']
    for k,h in d['outputs'].items():assert sha(AUDIT/(k+'.csv'))==h
    review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'inference'))
    if p.parse_args().stage==CLOSE:run()
    else:evaluate(TRIAL,'mechanism',effects())
