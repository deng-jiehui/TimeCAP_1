"""Evaluate appointment and within-appointment decisions with a frozen reading policy."""
from value_querysplit import (np,read,publish,digest,sha,Path,SEED,SEEDS,TASKS,CLOSE,TRIAL,
        ArgumentParser,monotonic,utc,lru_cache,table,HOME,prior,METHODS,DECISION,MEASURE,STOCK,JOINT,
        SHUFFLE,ANONYMOUS,NET,NUMBER_GATE,IDENTITY_GATE,REMOVE,POOL_NAME,BUY,STOP,FIXED,QUESTION,
        SELECTION,RAW,TRANSFER,PREFER,MATCH,earlier,orders,LOCK,CHECK,ROOT,FORCED,reserved)
from value_actionreview import (PRIMARY,PRIOR,CLOUD,TRIAL as OLD,BENCH,BENCHMARKS,REDACT,AFFIRM,LATE,
        load,marker,EXTRA,OVERRIDE,propagate,counts,compare,mark,result,pick,freeze,review_calibration,
        strict,evaluate,FIELDS)
import value_actionreview,value_querysplit,value_trials,value_incrementcontrol

HISTORY=(*BENCHMARKS,SELECTION,RAW)
CONTROL=(REDACT,AFFIRM,LATE)
ATTACH='two_plus_selection'
PEER='two_plus_price'
PAIRED=MATCH+FIXED
APPEND={ATTACH:DECISION,PEER:PAIRED}
RECEIPTS=HOME/'receipts'


def effects():
    return [','.join([DECISION,*(u for u in METHODS if u!=DECISION),*HISTORY,*CONTROL]),
           ','.join([ATTACH,BENCH,PEER]),','.join([JOINT,MEASURE,PRIMARY,FIXED]),
           ','.join([POOL_NAME,FIXED,PRIMARY,STOCK]),','.join([MEASURE,FIXED,PRIMARY])]


def config():
    assert reserved()
    return dict(code=sha(Path(__file__)),source=sha(mark(OLD,CLOSE)),orders=sha(LOCK),evidence=sha(CHECK),
        seed=SEED,seeds=list(SEEDS),effects=effects(),main=DECISION,terms=list(METHODS),
        receipts=[[sha(marker(t,l))for l in (0,EXTRA)]for t in TASKS],inputs=[sha(Path(m.__file__))for m in
            (value_actionreview,value_querysplit,value_trials,value_incrementcontrol)])


def forecast(t,s):
    assert s==CLOSE
    z=prior(t,s);d=result(OLD,t,s)
    np.testing.assert_array_equal(z['ids'],d['ids'])
    methods={k:pick(d,k)for k in HISTORY}
    q=orders(t);_,a=earlier(t)
    for key in CONTROL:q[key]=q[DECISION]
    g=load(t,0);lag=load(t,EXTRA)
    logs=[];checks=[]
    for k in (*METHODS,*CONTROL,*APPEND):
        parent=BENCH if k in APPEND else PRIMARY
        p=methods[parent];base=z|dict(p=p['p'],pred=p['pred'])
        src=APPEND.get(k,k);h=lag if k==LATE else g
        out=propagate(base,q[src],h,a,OVERRIDE if k==AFFIRM else k)
        methods[k]=out
        logs.extend(counts(t,k,base,out))
    np.testing.assert_array_equal(methods[REDACT]['p'],z['p'])
    for k in (*(MATCH+v for v in FORCED),*CONTROL):
        np.testing.assert_array_equal(methods[DECISION]['asked'],methods[k]['asked'])
    for k,u in ((FIXED,TRANSFER),(QUESTION,PREFER)):
        item=pick(d,u)
        for name in FIELDS:np.testing.assert_array_equal(item[name],methods[k][name])
    for k in (*METHODS,*CONTROL,SELECTION,RAW):
        if k!=DECISION:checks.extend(compare(t,k,methods[DECISION],methods[k]))
    f=RECEIPTS/(t+'.json')
    v=dict(counts=logs,paired=checks)
    if f.exists():assert read(f)==v
    else:publish(f,v)
    return methods


def run():
    start=monotonic()
    freeze(TRIAL,CLOSE,config(),forecast,False)
    path=RECEIPTS/'complete.json'
    files={t:sha(RECEIPTS/(t+'.json'))for t in TASKS}
    if not path.exists():
        summary={}
        for key in ('counts','paired'):
            items=[r for t in TASKS for r in read(RECEIPTS/(t+'.json'))[key]]
            summary[key]=table(RECEIPTS/(key+'.csv'),items)
        publish(path,dict(summary=summary,files=files,source=sha(mark(TRIAL,CLOSE)),
               utc=utc(),seconds=monotonic()-start))
    u=read(path)
    assert u['source']==sha(mark(TRIAL,CLOSE))and u['files']==files
    assert all(v==sha(RECEIPTS/(k+'.csv'))for k,v in u['summary'].items())
    review_calibration(TRIAL)


if __name__=='__main__':
    ap=ArgumentParser();ap.add_argument('phase',choices=(CLOSE,'inference'))
    if ap.parse_args().phase==CLOSE:run()
    else:evaluate(TRIAL,'mechanism',effects())
