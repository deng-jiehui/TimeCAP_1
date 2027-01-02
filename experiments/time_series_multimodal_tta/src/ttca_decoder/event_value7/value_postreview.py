"""Cross the pre-search policy and post-search keep rule with identical appointments and replies."""
from value_postfit import (ROOM,CREDIT,MAIN,SHORT,MODES,Path,sha,read,digest,publish,current,ArgumentParser,
        GAIN,PERMUTE,FIX,np,catalog,SEEDS,SEED,TASKS,utc,table,monotonic,note,RAW,NAMES,
        PREFLIGHT,predictions,ORDER,reserved,CLOSE)
from value_actionreview import (SELECTION,ANONYMOUS,NUMBERS,TRANSFER,PREV,REFUSE,BUY,NOREWARD,EXCLUDE,
    PREFER,MATCH,EXACT,PAIRED,ARMS,TRIAL as OLD,REDACT,AFFIRM,ALWAYS,PRIOR,PRIMARY,BENCH,AUTOREPORT,
    BENCHMARKS,load,marker,prior,propagate,orders,strict,counts,compare,freeze,mark,result,pick,
    review_calibration,evaluate,FIELDS)
from value_acceptance import TOL
from value_actionfit import lru_cache
from value_incrementcontrol import ALWAYS as DIRECT
import value_postfit,value_actionreview,value_acceptance,value_trials,value_incrementcontrol

TRIAL='trainedkeep'
LEDGER=ROOM/'paired'
FULL='learned'
NAIVE='uncalibrated'
ZERO='no_details'
OLS='numeric'
REVERSE='random_reward'
NET='correctness'
CHECK='both_orders'
FRACTION='respect_fraction'
GATES=(FULL,NAIVE,ZERO,OLS,REVERSE,NET,CHECK)
JOINT='ask_keep'
FIXED='standalone'
PEER='same_day'
EXTRA='case_'
OLD_RULE='before_'
COMPOSE={JOINT:SELECTION,PEER:PAIRED,FIXED:TRANSFER}
COMPOSE.update({EXTRA+k:k for k in ARMS if k not in COMPOSE.values()})
FOIL='peer_'
LINKS={k:SELECTION for k in (*GATES[1:],FRACTION)}
LINKS.update({FOIL+k:PAIRED for k in (*GATES[1:],FRACTION)})
REFERENCES=(*BENCHMARKS,SELECTION,PAIRED,TRANSFER,AFFIRM,REDACT,ALWAYS)


def effects():
    principal=(*REFERENCES,*(k for k in COMPOSE if k!=JOINT),*GATES[1:],FRACTION)
    return [','.join((JOINT,*principal)),','.join((PEER,PAIRED,PRIMARY,FIXED)),
        ','.join((FIXED,PRIMARY,TRANSFER)),*(','.join((k,FOIL+k))for k in (*GATES[1:],FRACTION))]


def evidence():
    x=predictions(MAIN);h=predictions(SHORT)
    f=x[GAIN].mean(-1)
    scores={FULL:f,NAIVE:x[RAW].mean(-1),ZERO:h[GAIN].mean(-1),
        OLS:np.broadcast_to(current()['control'],f.shape),REVERSE:x[PERMUTE].mean(-1),
        NET:x[FIX].mean(-1),CHECK:x[GAIN].min(-1)}
    assert set(scores)==set(GATES)
    assert all(m.shape==f.shape and np.isfinite(m).all()for m in scores.values())
    return scores


def matched(t,q,g,records):
    # The offline replay contains many mutually exclusive responses. Only the recorded purchase can be read.
    arr=np.full(q.shape,-1,int)
    for loc,d in enumerate(records):
        if d['t']!=t:continue
        i=d['i'];j=d['j']
        who=q[:,i]==j
        assert (arr[who,i]<0).all()
        arr[who,i]=loc
    ii,jj=np.where(q>=0);field=q[ii,jj]
    active=g['seen'][jj,field]&(np.abs(g['x'][jj,field]).max(-1)>TOL)
    np.testing.assert_array_equal(arr[ii,jj]>=0,active)
    assert np.all(arr[q<0]==-1)
    return arr


def decide(indices,score):
    assert indices.shape[0]==score.shape[0]
    ok=indices>=0
    i,j=np.where(ok)
    accept=np.zeros_like(ok)
    accept[i,j]=score[i,indices[i,j]]>0.
    return accept


def filter_(z,source,accept):
    d=dict(source)
    assert not np.any(accept&~source['observed'])
    d['step']=np.where(accept,source['step'],0.)
    d['p']=np.where(accept[:,:,None],source['p'],z['p'])
    d['pred']=np.where(accept,source['pred'],z['pred'])
    strict(z,d)
    return d


@lru_cache(1)
def learned():return evidence()


def expand(z,t,requests,a,g,estimates,records):
    out={}
    for method,source in COMPOSE.items():
        q=requests[source]
        x=matched(t,q,g,records)
        direct=propagate(z,q,g,a,DIRECT)
        out[method]=filter_(z,direct,decide(x,estimates[FULL]))
        if source not in (SELECTION,PAIRED):continue
        anchored=propagate(z,q,g,a,'old')
        for arm,u in LINKS.items():
            if source!=u:continue
            k=arm.removeprefix(FOIL)
            if k==FRACTION:
                d=filter_(z,anchored,decide(x,estimates[FULL]))
            else:d=filter_(z,direct,decide(x,estimates[k]))
            out[arm]=d
    return out


def verify(z,res,old):
    for name,src in (COMPOSE|LINKS).items():
        for k in ('asked','request','observed'):np.testing.assert_array_equal(res[name][k],pick(old,src)[k])
    np.testing.assert_array_equal(res[REDACT]['p'],z['p'])
    np.testing.assert_array_equal(res[JOINT]['asked'],res[PEER]['asked'])
    for k in (JOINT,*GATES[1:]):
        use=res[k]['step']>0.
        np.testing.assert_array_equal(res[k]['p'][use],res[AFFIRM]['p'][use])


def spec():
    assert reserved()
    return dict(pre=sha(ORDER),sources=sha(mark(OLD,CLOSE)),reader=sha(CREDIT),preflight=sha(PREFLIGHT),
       code=sha(Path(__file__)),model=[sha(note(NAMES[k]))for k in MODES],primary=JOINT,
       claims=effects(),seed=SEED,seeds=list(SEEDS),gates=list(GATES),requests=COMPOSE,
       controlled=LINKS,fields=[sha(marker(t,0))for t in TASKS],procedures=[sha(Path(v.__file__))for v in
             (value_postfit,value_actionreview,value_acceptance,value_trials,value_incrementcontrol)])


def forecast(t,s):
    assert s==CLOSE
    q,a=orders(t)
    z=prior(t,s);g=load(t,0)
    frozen=result(OLD,t,s)
    np.testing.assert_array_equal(z['ids'],frozen['ids'])
    out={k:pick(frozen,k)for k in REFERENCES}
    decisions=expand(z,t,q,a,g,learned(),current()['entries'][s])
    assert set(decisions)==set(COMPOSE)|set(LINKS)and not set(out)&set(decisions)
    out.update(decisions)
    verify(z,out,frozen)
    logs=[u for k,d in decisions.items()for u in counts(t,k,z,d)]
    paired=[u for k,d in decisions.items()if k!=JOINT for u in compare(t,k,decisions[JOINT],d)]
    f=LEDGER/(t+'.json')
    rows=dict(counts=logs,paired=paired)
    if f.exists():assert read(f)==rows
    else:publish(f,rows)
    return out


def run():
    tic=monotonic()
    freeze(TRIAL,CLOSE,spec(),forecast,False)
    f=LEDGER/'complete.json'
    files={t:sha(LEDGER/(t+'.json'))for t in TASKS}
    if not f.exists():
        outputs={}
        for name in ('counts','paired'):
            values=[v for t in TASKS for v in read(LEDGER/(t+'.json'))[name]]
            outputs[name]=table(LEDGER/(name+'.csv'),values)
        publish(f,dict(source=sha(mark(TRIAL,CLOSE)),tasks=files,tables=outputs,utc=utc(),seconds=monotonic()-tic))
    d=read(f)
    assert d['source']==sha(mark(TRIAL,CLOSE))and d['tasks']==files
    for k,h in d['tables'].items():assert h==sha(LEDGER/(k+'.csv'))
    review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=(CLOSE,'inference'))
    if p.parse_args().step==CLOSE:run()
    else:evaluate(TRIAL,'mechanism',effects())
