"""Reserve the next field without knowing its answer. Counterfactual answers never set today's price."""
from value_singlefield import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,
    PAPER,CLOCKS,ZONE,KEEP,fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,HOME,PREVIOUS,POLICIES,STANDARD,items,EXTEND,
    batches,subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE,TOL,ENOUGH,accepted,
    combinations,normal,control,orientation,split_times,evidence,linked,VIEW,PLAN,AREA,SUMMARY,
    pairs,components,held,STOCK,IDEA,QUERIES,EFFORT,HIDE,HIDDEN,COLD,MIXED,FLIP,VOID,OLD,LABEL,
    BARE,FREE,AGENDA,answers,shortlist,PAIRWISE,TOP,EXTRA,BOARD,PRICES,LEDGER,PILOT,STABLE,WIDE,
    CHOICE,OBJECT,REVERSE,WORD,NEAR,PASSED,RANK,COVER,SKIP,FIRST,CROSS,POOL,profile,training,
    measures,predictions)
from value_counterretain import (PRIMARY,PRIOR,CLOUD,BENCH,AUTOREPORT,COMP,ALWAYS,REDACT,DELAY,
    starting,state,possible,strict,absent,mark,freeze,metadata,review_calibration,evaluate,reserve)
from value_countertest import probe,seen
from value_trials import result,pick
import value_singlefield,value_counterretain,value_countertest,value_trials

TRIAL='unitreceipt'
DIR=AREA/'orders'
REQUIRED='mandatory'
EARLYRULE='no_accept_training'
BEST='best_paired'
CONSERVE='best_abstain'
FIXED='best_day'
ASK=(*POOL,*CROSS,REQUIRED,EARLYRULE,BEST,CONSERVE,FIXED)
ADJUST=(*ASK,ALWAYS,REDACT,DELAY)
ACTUAL='equal'
ACTUAL_PEER='equal_auto'
EQUIVALENT=(RANK,WORD,NEAR,BEST,ALWAYS,REDACT)
CONTROL=(*ADJUST,ACTUAL,ACTUAL_PEER)


def primary():
    return [','.join([EFFORT,PRIOR,PRIMARY,PILOT,STABLE,WIDE,FIXED,BEST,CONSERVE,
           HIDE,HIDDEN,COLD,WORD,NEAR,VOID]),HIDE+','+COLD,HIDDEN+','+COLD,
           ACTUAL+','+ACTUAL_PEER,WORD+','+NEAR]


def mechanism():
    return [','.join([EFFORT,MIXED,FLIP,OBJECT,REVERSE,LABEL,OLD,BARE,FREE,
             PASSED,RANK,COVER,SKIP,FIRST,REQUIRED,EARLYRULE,ALWAYS,REDACT,DELAY,CHOICE]),
             PILOT+','+PRIMARY,WIDE+','+PRIMARY]


def candidate_groups(h,ids):
    # Compare every automatic choice with the same service and class pair, allowing learned retention.
    by=defaultdict(list)
    for j in ids:
        r=h[j]
        by[r['kind'],r['a'],r['b']].append(j)
    return by


def decisions(board,allowed,scores,raw):
    by=board['options']
    plan={k:reserve(scores,by[k],allowed)for k in POOL}
    q=plan[EFFORT];paid=q>=0
    for k in CROSS:
        plan[k]=np.array([board['matched'][k][str(u)]if u>=0 else -1 for u in q])
    plan[REQUIRED]=reserve(scores,by[EFFORT],np.ones_like(allowed),True)
    plan[EARLYRULE]=reserve(raw,by[EFFORT],allowed)
    plan[FIXED]=reserve(scores,by[WIDE],paid,True)
    h=board['ids'];groups=candidate_groups(h,by[WIDE])
    best=np.full(len(q),-1,int)
    for i in np.flatnonzero(paid):
        r=h[q[i]];idx=groups[r['kind'],r['a'],r['b']]
        best[i]=idx[int(np.argmax(scores[i,idx]))]
    plan[BEST]=best
    keep=best.copy()
    ix=np.flatnonzero(paid)
    keep[ix[scores[ix,best[ix]]<=0.]]=-1
    plan[CONSERVE]=keep
    for k in (WORD,NEAR,BEST,RANK,FIXED):np.testing.assert_array_equal(plan[k]>=0,paid)
    assert set(plan)==set(ASK)
    return plan


def choose(t,s):
    z=prior(t,s);ok=possible(z);n=len(ok);rows=[]
    if t not in eligible():
        return {k:np.full(n,-1,int)for k in ASK}|dict(ids=z['ids'],a=np.zeros((0,2)),allowed=ok),rows
    h=training(t)
    d=subset_(combine(t),h['index'])
    assert d['end'].max()<min(z['times'])
    np.testing.assert_equal(h['ids'],d['ids'])
    a=amounts(h);g=accepted(d,h)
    now=z['p'].mean(0)
    scores=price(g,now,h['p'])
    raw=price(evaluate_actions(d,h,np.ones_like(a)),now,h['p'])
    b=profile()[t]
    plan=decisions(b,ok,scores,raw)
    for i in np.unique(plan[EFFORT]):
        if i<0:continue
        row=b['ids'][i]
        rows.append(dict(task=t,code=int(i),**row,paid=int((plan[EFFORT]==i).sum()),
              lo=float(a[i,0]),hi=float(a[i,1]),before=int(g['active'][:,i].sum()),
              net=float(g['delta'][:,i].sum()),benefit=float(g['gain'][:,i].sum())))
    return plan|dict(ids=z['ids'],a=a,score=scores,raw=raw,allowed=ok),rows


def manifest(s):return DIR/s/'complete.json'


def spec(s):
    return dict(code=sha(Path(__file__)),trial=TRIAL,seed=SEED,seeds=list(SEEDS),s=s,training=sha(LEDGER),
         board=sha(PRICES),anchor=metadata(s),prior=sha(mark(COMP,s)),main=primary(),second=mechanism(),
         variants=list(CONTROL),parents=[sha(Path(m.__file__))for m in
              (value_singlefield,value_counterretain,value_countertest,value_trials)])


@lru_cache(2)
def prebook(s):
    tic=monotonic();cfg=spec(s)
    f=manifest(s)
    if not f.exists():
        files={};rows=[]
        for t in TASKS:
            g=f.parent/(t+'.json');a=g.with_suffix('.npz')
            if not g.exists():
                plan,log=choose(t,s)
                write_file(a,plan)
                publish(g,dict(cfg=cfg,file=sha(a),log=log))
            r=read(g);assert r['cfg']==cfg and r['file']==sha(a)
            files[t]=sha(g);rows.extend(r['log'])
            print(utc(),t,s,len(r['log']),round(monotonic()-tic,1),flush=True)
        publish(f,dict(cfg=cfg,files=files,log=rows,utc=utc(),seconds=monotonic()-tic))
    r=read(f)
    assert r['cfg']==cfg
    return r


@lru_cache(14)
def paid(t,s):
    f=manifest(s).parent/(t+'.json')
    assert sha(f)==prebook(s)['files'][t]and sha(f.with_suffix('.npz'))==read(f)['file']
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as a:q=dict(a)
    np.testing.assert_equal(q['ids'],prior(t,s)['ids'])
    return q


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'review'))
    print(utc(),prebook(p.parse_args().stage)['seconds'])
