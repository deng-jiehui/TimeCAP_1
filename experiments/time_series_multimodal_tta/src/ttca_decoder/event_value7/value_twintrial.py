"""Freeze a full, same-sample decision table before scoring the repeated calibration history."""
from value_twincases import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,ROOT,BANK,archive,Counter,base,DIRECTIONS,curriculum,
    CLOSE,TRAIN,eligible,prior,combine,indices,subset_,batches,pay,accepted,bids,possible,reserve,
    reserve_force,amounts,TOL,MAXIMUM,ENOUGH,PREMIUM,RIDGE,SUPPORT_MIN,incidence,program,purchase,values,
    full,opportunities,source,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,PRIMARY,PRIOR,ALWAYS,REDACT,
    mark,freeze,result,pick,review_calibration,evaluate,BOTH,SCHEME,EXTRA,STATS,TOPIC,TEXT,PAID,
    HIDDEN,MOVED,FIT,ledger,snapshot,transition)
from value_twinask import (MAIN,SIGN,NEAR,subjects,direction_score,matrix)
import value_twincases as replay
import value_twinask as writers
import value_sensemenu as first
import value_senseorders as former

from value_twinorders import (TRIAL,MENU,AUTO,TARGET,QUERY,WIDE,ONLY,NO_RANK,SINGLE,NO_REWRITE,
    BOTH_SIGNS,PAST,SIGNLESS,FULL,OVERALL,AFFIRM,RAW,MATCH,HINT,DAY,ONE,SAME,REVERSE,REMOVE,KEEP,
    FORCE,LOOSE,FIRSTS,ASSIGNED,ARMS,note,execute,orders)
import value_twinorders as bidding
import value_wiretrial as prev
from value_countertest import probe,seen,TOP
import value_countertest,value_trials

RUN=ROOT/'responses'
PREVIOUS='uncoupled'


def primary():
    return [','.join([BOTH,PRIOR,PRIMARY,WIDE,DAY,MATCH,HINT,prev.LEGACY,prev.MIX,prev.INDEPENDENT,
              AUTO,TARGET,QUERY,NEITHER,NO_TOPIC,NO_WORD,REDACT,SINGLE,FULL]),
       QUERY+','+AUTO,TARGET+','+AUTO]


def further():
    return [','.join([BOTH,SHUFFLED,FLIPPED,ONLY,NO_RANK,NO_REWRITE,BOTH_SIGNS,SIGNLESS,ONE,
          SAME,REVERSE,REMOVE,KEEP,FORCE,LOOSE,OVERALL,AFFIRM,PAST,RAW,ALWAYS,PREVIOUS]),
          WIDE+','+PRIMARY,FULL+','+WIDE,PAST+','+PREVIOUS]


def collect(t,z,d):
    n,k=z['p'].shape[1:]
    if t not in eligible():
        j=np.empty((n,0),int);v=j.astype(bool)
        return dict(x=np.zeros((n,0,k)),seen=v,ready=v,known=j,bill=j,latest=j,
             receipt=j,trigger=v,a=np.empty((0,2))),0
    model=curriculum()[t];m=model['fields'];rules=model['actions']
    f=np.array([r['measure']for r in rules],int)
    offer=np.zeros((n,len(rules)),bool)
    for u in ASSIGNED:
        idx=np.flatnonzero(d[u]>=0)
        offer[idx,d[u][idx]]=True
    rows,cols=np.nonzero(offer)
    ask=np.zeros((n,len(m)),bool)
    ask[rows,f[cols]]=True
    v=purchase(t,z,m,ask);a=combine(t)
    assert a['end'].max()<z['times'].min()
    h=full(t,a,m);x=values(archive(t),indices(t,z),v)
    u,history,signals,counts=transition(a,z,h,x,model)
    assert not np.any(v['seen']&~ask)
    return dict(x=np.where(offer[:,:,None],u['shift'],0.),ready=u['hit']&offer,known=v['count'][:,f]*offer,
        seen=v['seen'][:,f]&offer,bill=v['bill'][:,f]*offer,latest=v['latest'][:,f]*offer,
        receipt=np.where(offer,f[None],-1),trigger=u['condition']&offer,
        a=ledger(t)['fitted']),int(v['ticket'].sum())


def answer(t,z,arm,d,g):
    mode=arm if arm in (REDACT,ALWAYS)else ALWAYS if arm==RAW else BOTH
    q=d[BOTH]if arm in (REDACT,ALWAYS)else d[arm]
    v,c,h=probe(z,q,g,g['a'],TOP,mode)
    base.strict(z,v)
    reading=np.where(q>=0,seen(q,g,'receipt'),-1)
    triggered=seen(q,g,'trigger')
    assert not np.any(h['modified']&~triggered)
    assert np.all(h['latest']<z['times'])
    assert np.array_equal(h['seen'],h['hits']>0)
    h.update(receipt=reading,trigger=triggered)
    c.update(task=t,arm=arm,words=0,trigger=int(triggered.sum()),
            seen_not_used=int((h['seen']&~h['modified']).sum()),
            unique=len(np.unique(reading[reading>=0])),
            records_accessed=int(h['hits'].sum())if mode!=REDACT else 0)
    return v,c,h


def setting(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),method=TRIAL,stage=s,
            menu=sha(MENU),archive=sha(replay.PAST),requests=sha(note(s)),hypotheses=primary(),
            secondary=further(),arms=list(ARMS),previous=sha(FIT),
            old=[sha(mark(j,s))for j in ('sensereplay','topicunion','focus')]if s==CLOSE else [],
            modules=[sha(Path(m.__file__))for m in
            (bidding,first,writers,source,replay,prev,value_countertest,value_trials)])


def suite(t,s):
    z=prior(t,s);d=orders(t,s);scores=prev.older(t,z,s)
    assert set(scores).isdisjoint(ARMS)
    if s==CLOSE:
        previous=result('sensereplay',t,s)
        np.testing.assert_equal(previous["ids"],z["ids"])
        scores[PREVIOUS]=pick(previous,BOTH)
    np.testing.assert_equal(d['ids'],z['ids'])
    g,purchases=collect(t,z,d);rows=[];traces={}
    for k in ARMS:
        v,c,h=answer(t,z,k,d,g)
        scores[k]=v;rows.append(c);traces[k]=h
    for name in ('pred','p'):np.testing.assert_equal(scores[REDACT][name],z[name])
    for k in (MATCH,HINT,REDACT,ALWAYS,SAME,REVERSE):
        for label in ('cost','hits','untaken'):
            np.testing.assert_equal(traces[k][label],traces[BOTH][label])
    for k in (REVERSE,SAME,REDACT,ALWAYS):
        np.testing.assert_equal(traces[k]['receipt'],traces[BOTH]['receipt'])
    for k in (DAY,ONE,REMOVE,KEEP):
        np.testing.assert_equal(traces[k]['untaken'],traces[BOTH]['untaken'])
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),
             **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(cfg=setting(s),rows=rows,purchases=purchases,file=sha(p)))
    v=read(f)
    assert v['cfg']==setting(s)and v['file']==sha(p)and rows==v['rows']
    return scores


def run(s):
    if s=='details':evaluate(TRIAL,'secondary',further());return
    tic=monotonic();execute(s);cfg=setting(s)
    freeze(TRIAL,s,cfg,suite,False)
    f=RUN/s/'complete.json';rows=[];files={}
    for t in TASKS:
        path=f.parent/(t+'.json');m=read(path)
        assert m['cfg']==cfg and m['file']==sha(path.with_suffix('.npz'))
        files[t]=sha(path);rows+=m['rows']
    if not f.exists():
        publish(f,dict(cfg=cfg,files=files,trial=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),rows),
                 seconds=monotonic()-tic,utc=utc()))
    v=read(f)
    assert v['cfg']==cfg and files==v['files']and sha(mark(TRIAL,s))==v['trial']
    assert sha(f.with_suffix('.csv'))==v['table']
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review','details'))
    run(p.parse_args().stage)
