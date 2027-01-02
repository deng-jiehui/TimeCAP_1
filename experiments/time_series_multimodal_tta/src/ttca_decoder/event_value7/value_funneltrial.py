"""Freeze shortlists before reading the current reports. Inherit previous automatic results by ID."""
from value_funnelorders import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,PANEL,scope,calendar,TRAINED,MISPAIRED,AVERAGE,
    AXES,UNIT,K,RIDGE,eligible,aligned,archive,estimates,regions,SPEC,combine,prior,
    TRAIN,EARLY,CLOSE,batches,subset_,possible,pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,control,normal,shift,fit_step,
    SUMMARY,credit,witnesses)
from value_funnelorders import (STUDY as TRIAL,TRIAL as PREVIOUS,KEEP,SHELF,PROPOSALS,AUTO,TARGET,QUERY,FULL,SIMPLE,GROUP,DAY,EVENT,SOURCE,
    BUDGET,CLASS,DIRECT_DAY,SINGLE,ONLY,DO,OPEN,FAVORITE,TITLE,TERMS,FIRST,FREE,
    LITERAL,DIRECT_READ,ALL_DIRECT,ACTED,SLOTS,OWN,MATCH,BUY,SCANS,ARMS,primary,further,
    candidates,notice,freeze_orders,booked)
import value_funnelorders,value_trials,value_countertest

from value_funnelorders import PLANS,DIRECT,BRIDGE,FALSE,REVERSE,FALLBACK,ROOT
from value_crossevaluate import serve,supply,RUN as OLD
import value_crossevaluate,value_crossledger,value_crossreader

RUN=ROOT/'responses'


def cfg(s):
    return dict(code=sha(Path(__file__)),trial=TRIAL,stage=s,seed=SEED,seeds=list(SEEDS),
        orders=sha(notice(s)),library=sha(PROPOSALS),arms=list(ARMS),previous=sha(mark(PREVIOUS,s)),log=sha(OLD/s/'complete.json'),main=primary(),other=further(),
        parents=[sha(Path(m.__file__))for m in (value_funnelorders,value_crossevaluate,value_crossledger,value_crossreader,
                          value_countertest,value_trials)])


def policy(name):
    order=name if name in BUY else DO if name==ACTED else BOTH
    reader=(DIRECT if name in (SIMPLE,ALL_DIRECT,DIRECT_DAY,DIRECT_READ)else
            name if name in (FALSE,REVERSE,FALLBACK)else BRIDGE)
    gate=REDACT if name==REDACT else ALWAYS if name in (ALWAYS,ACTED)else BOTH
    return order,reader,gate


def instructions(q):
    by={k:[]for k in PLANS}
    for name in ARMS:
        order,reader,_=policy(name);a=q[order]
        by[reader].append(a[a>=0])
    return {key:np.unique(np.concatenate(v))for key,v in by.items()}


def suite(t,s):
    z=prior(t,s);q=booked(t,s);scores=starting(t,s)
    assert set(scores).isdisjoint(ARMS)
    old=result(PREVIOUS,t,s)
    for k in ('ids','times','ix'):np.testing.assert_equal(z[k],old[k])
    for k in ('p','pred'):np.testing.assert_equal(pick(old,PRIMARY)[k],z[k])
    keys=instructions(q)
    services={k:supply(t,z,used,k)for k,used in keys.items()}
    cache={};traces={};rows=[]
    for name in ARMS:
        question,reader,mode=policy(name)
        ask=q[question];key=(reader,mode,ask.tobytes())
        if key not in cache:cache[key]=serve(z,ask,keys[reader],services[reader],mode)
        u,c,d=cache[key]
        scores[name]=u;traces[name]=d;rows.append(dict(task=t,arm=name,**c))
    for name in (REDACT,FALLBACK):
        for field in ('p','pred'):np.testing.assert_equal(scores[name][field],z[field])
    for name in (BUDGET,CLASS,EVENT,SOURCE,DIRECT_DAY,REDACT,FALSE,REVERSE,FALLBACK,ALWAYS,DIRECT_READ):
        for attr in ('cost','hits','untaken'):
            np.testing.assert_equal(traces[name][attr],traces[BOTH][attr])
    for name,cols in ((CLASS,('kind',)),(EVENT,('who','topic')),(SOURCE,('src',))):
        for key in cols:np.testing.assert_equal(traces[name][key],traces[BOTH][key])
    old_rows={r['arm']:r for r in read(OLD/s/(t+'.json'))['rows']}
    for name,source in KEEP.items():
        scores[name]=pick(old,source)
        rows.append(old_rows[source]|dict(arm=name))
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),**{'tested_'+k:v for k,v in keys.items()},
               **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(spec=cfg(s),rows=rows,trace=sha(p)))
    m=read(f);assert m['rows']==rows and m['spec']==cfg(s)and m['trace']==sha(p)
    return scores


def run(s):
    if s=='details':
        evaluate(TRIAL,'secondary',further());return
    tick=monotonic()
    freeze_orders(s);spec=cfg(s)
    freeze(TRIAL,s,spec,suite,False)
    end=RUN/s/'complete.json';log=[];files={}
    for t in TASKS:
        f=end.parent/(t+'.json');m=read(f)
        assert m['spec']==spec and m['trace']==sha(f.with_suffix('.npz'))
        log+=m['rows'];files[t]=sha(f)
    if not end.exists():
        publish(end,dict(files=files,spec=spec,table=table(end.with_suffix('.csv'),log),
                 trial=sha(mark(TRIAL,s)),seconds=monotonic()-tick,utc=utc()))
    b=read(end)
    assert b['files']==files and b['spec']==spec and b['trial']==sha(mark(TRIAL,s))
    assert b['table']==sha(end.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review','details'))
    run(p.parse_args().stage)
