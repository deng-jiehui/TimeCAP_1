"""Freeze paid two-record requests on the common prior before opening either reply. No calibration y."""
from value_pairrepair import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,write_file,eligible,prior,MAXIMUM,
    ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,FIRST,SECOND,THIRD,source,registered,extra,REGISTER,
    MEAN,ADDED,mark,result,pick,absent,strict,posterior,choose,forecast,locate,
    ROOT,CACHE_,SEAL,PREVIOUS,MECHANISM,venues,new_prior,train,options,view,compare,producer,END,
    ledger,payoff,offered,infer,weights,BOTH,NO_TOPIC,NO_WORD,NEITHER,FACTOR,WORK,CLOSED,RESULT,
    completed,finish,RECOVERY,UPFRONT,BLOCK,TAG,repairs,revised,PILOT,WRITER,HEADER,RANK)
from value_countertest import probe,seen,TOP,ALWAYS,REDACT
from value_family import pairs,evaluate
from value_trials import freeze,review_calibration
from value_topicunion import PRIMARY,PRIOR
import value_pairrepair,value_duelledger,value_contrastbase,value_trials,value_countertest

from value_purchases import value
import value_purchases

STUDY='realcomparison'
ORDERS=WORK/'orders'
SCORES=WORK/'replies'
AUTO='unlimited_auto'
SAME='same_dates'
CONTRACT='same_publisher'
QUANTITY='same_measurement'
FORCE='accept_order'
UNCAPPED='automatic_backup'
RECEIVED='same_delivery'
OTHER='same_auto'
LATE='later_publication'
LENIENT='accept_missing_role'
ORIGINAL='fixed_original'
FOLLOW=BLOCK+BOTH
MAIN=TAG+BOTH
FULL=(BOTH,FOLLOW,MAIN)
PRE=tuple(dict.fromkeys([x+k for x in ('',BLOCK,TAG)for k in FACTOR]+[ORIGINAL]))
MODES=(SAME,CONTRACT,QUANTITY,FORCE,UNCAPPED,LENIENT)
ASSIGNED=PRE+(AUTO,)+tuple(x+k for x in ('',BLOCK,TAG)for k in MODES)
CHECKS=(RECEIVED,OTHER,LATE,ALWAYS,REDACT)
ARMS=ASSIGNED+tuple(x+k for x in ('',BLOCK,TAG)for k in CHECKS)


def setup():
    return dict(seed=SEED,seeds=list(SEEDS),owner=sha(Path(__file__)),learning=sha(END),
         proposals=[sha(f)for f in (CLOSED,RESULT,RECOVERY)],arms=list(ARMS),when=THIRD,
         min_count=ENOUGH,bound=MAXIMUM,raw_counterfactuals=True,
         libs=[sha(Path(m.__file__))for m in (value_pairrepair,value_duelledger,value_contrastbase,
              value_countertest,value_trials,value_purchases)])


@lru_cache(1)
def strategies():
    rows=[]
    for x,items in [('',completed()),(BLOCK,finish()),(TAG,revised(BLOCK,finish()))]:
        for v in items:
            rows.append(v|dict(strategy=x+v['arm']))
    for v in revised(UPFRONT,completed()):
        if v['arm']==BOTH:rows.append(v|dict(strategy=ORIGINAL))
    return rows


@lru_cache(7)
def terms(t):
    return [r for s in venues(t)for r in options(t,s)]


def prices(t,z):
    p=z['p'].mean(0);g=[];backup=[]
    for s in venues(t):
        v=ledger(t,s)
        if not v:continue
        use=v['step']==THIRD
        assert np.all(train(t)['end'][v['index'][use]]<min(z['times']))
        h=offered(v,use,p)
        _,b=value(v['gain'][use],v['delta'][use],v['active'][use],weights(p,v['p'][use]))
        g.append(h);backup.append(b)
    if not g:return np.empty((len(p),0)),np.empty((len(p),0))
    score=np.column_stack(g)
    assert score.shape==(len(p),len(terms(t)))
    return score,np.column_stack(backup)


def match(q,groups):
    if not len(groups):return np.zeros((len(q),0),bool)
    gr=np.asarray(groups)
    return (q[:,None]>=0)&(gr[q,None]==gr[None,:])


def contexts(t,z):
    b,a=forecast(z)
    groups=defaultdict(list)
    lookup={(r['service'],r['index']):j for j,r in enumerate(terms(t))}
    assert len(lookup)==len(terms(t))
    for r in strategies():
        if r['t']!=t:continue
        active=(a==r['a'])&(b==r['b'])
        if r['instant']:active&=(z['start']==z['times'])
        k=r['strategy'];j=r['index']
        if j>=0:groups[k].append((lookup[r['service'],j],active))
        if k in FULL:
            x=k[:-len(BOTH)];q=j if x==TAG else r['relaxed']
            if q>=0:groups[x+LENIENT].append((lookup[r['service'],q],active))
    return groups


def permit(slots,shape):
    ok=np.zeros(shape,bool)
    for j,active in slots:ok[:,j]|=active
    return ok


def decide(t,z):
    cost,back=prices(t,z)
    n,m=cost.shape
    groups=contexts(t,z)
    all_=np.ones_like(cost,bool)
    val={};out={}
    for k in PRE+tuple(x+LENIENT for x in ('',BLOCK,TAG)):
        allowed=permit(groups[k],cost.shape)
        out[k]=choose(cost,allowed)
        val[k]=allowed.sum(1)
    out[AUTO]=choose(cost,all_)
    capacity=np.full(n,m)
    val[AUTO]=capacity
    rows=terms(t)
    for x in ('',BLOCK,TAG):
        start=x+BOTH;q=out[start]
        for mode,field in [(CONTRACT,'service'),(QUANTITY,'key')]:
            allowed=match(q,[r[field]for r in rows])
            out[x+mode]=choose(cost,allowed)
            val[x+mode]=allowed.sum(1)
        out[x+SAME]=np.where(q>=0,out[AUTO],-1);val[x+SAME]=capacity*(q>=0)
        for k in (SAME,CONTRACT,QUANTITY):np.testing.assert_equal(q>=0,out[x+k]>=0)
        permitted=permit(groups[start],cost.shape)
        out[x+FORCE]=choose(cost,permitted,back);val[x+FORCE]=val[start]
        np.testing.assert_equal(out[x+FORCE]>=0,permitted.any(1))
        out[x+UNCAPPED]=np.where(q>=0,q,out[AUTO]);val[x+UNCAPPED]=capacity
        assert np.all((q<0)|(out[AUTO]>=0))
    assert set(val)==set(out)==set(ASSIGNED)
    for k,q in out.items():assert not np.any((q>=0)&(val[k]==0))
    return out|dict(ids=z['ids'],available=np.column_stack([val[k]for k in ASSIGNED]))


def slip(s):return ORDERS/s/'complete.json'


def rules(s):
    return setup()|dict(start=sha(mark(ADDED,s)),stage=s,order=list(ASSIGNED))


def reserve(s):
    tic=monotonic();cfg=rules(s);f=slip(s)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        files={};summary=[]
        for t in TASKS:
            p=f.parent/(t+'.npz')
            header=p.with_suffix('.json')
            if not header.exists():
                a=decide(t,new_prior(t,s))
                write_file(p,a)
                rows=[dict(task=t,arm=k,n=len(a['ids']),questions=int((a['available'][:,i]>0).sum()),
                   pairs=int(a['available'][:,i].sum()),paid=int((a[k]>=0).sum()),
                   choices=len(np.unique(a[k][a[k]>=0])))for i,k in enumerate(ASSIGNED)]
                publish(header,dict(cfg=cfg,file=sha(p),rows=rows))
            h=read(header);assert h['cfg']==cfg and h['file']==sha(p)
            files[t]=sha(header);summary.extend(h['rows'])
        publish(f,dict(cfg=cfg,files=files,table=table(f.with_suffix('.csv'),summary),
           utc=utc(),seconds=monotonic()-tic))
    a=read(f);assert a['cfg']==cfg and a['table']==sha(f.with_suffix('.csv'))


def booked(t,s):
    f=slip(s);p=f.parent/(t+'.npz')
    a=read(f);g=p.with_suffix('.json')
    assert a['cfg']==rules(s)and sha(g)==a['files'][t]and read(g)['file']==sha(p)
    with np.load(p,allow_pickle=False)as x:return dict(x)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=(CLOSE,'review'))
    reserve(p.parse_args().stage)
