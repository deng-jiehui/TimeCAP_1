"""Read a directional question after a frozen reservation. Price only previously settled, actually gated updates."""
import value_topicprobe as alg
import value_setorder as policy
from value_topicprobe import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,digest,SPEC,TRAIN,EARLY,CLOSE,POINT,WX,GROUP,CONTRACT,PAPER,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,COUNT,eligible,services,prior,combine,write_file,records,expansion,
    evidence,MIN,TOL,ENOUGH,batches,subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE,
    STUDY,SHEET,ARCHIVE,LAUNCH,DIRECT,AUTO,LEARNED,OPEN_ONLY,ALLAT,TERM,QUESTION,PAIR,CROSS,
    sheets,past,update)
from value_setorder import (PRIMARY,PRIOR,CLOUD,BENCH,AUTOREPORT,COMP,ALWAYS,REDACT,DELAY,
    starting,state,possible,prediction,strict,absent,mark,freeze,metadata,review_calibration,evaluate,reserve)
import value_incrementcontrol,value_replyorder,value_pressreader,value_trials

TRIAL='topicdirection'
STOCK=STUDY/'replay'
SIMPLE='no_read_training'
FORCED='mandatory'
SAME='same_day'
ASK=(*ALLAT,*CROSS,SIMPLE,FORCED,SAME)
RUNS=(*ASK,REDACT,ALWAYS)
BASES=(PRIOR,PRIMARY,CLOUD,BENCH,AUTOREPORT)
MATCH=(*CROSS,SAME,ALWAYS,REDACT)


def hypotheses():
    return [','.join([TRUE,PRIOR,PRIMARY,AUTO,SAME,PAIR,QUESTION,TERM,ABSENT,SHIFT,PLAIN,LAUNCH,OPEN_ONLY,
        TRUE+DIRECT,SIMPLE,ALWAYS,FORCED,BENCH]),TERM+','+QUESTION,TRUE+DIRECT+','+ABSENT+DIRECT]


def accepted(z,h):
    # Estimate retention on strictly earlier outcomes when scoring the later training opportunities.
    ledger=[];through=np.empty(len(h['ids']),int)
    for cut in np.unique(h['through']):
        j=np.flatnonzero(h['through']==cut)
        earlier=z['end']<z['times'][j[0]]
        assert np.all(earlier== (z['end']<=cut))
        through[j]=int(np.max(z['end'][earlier],initial=-1))
        a=amounts({k:v[earlier]for k,v in h.items()})
        result=evaluate_actions(subset_(z,j),{k:v[j]for k,v in h.items()},a)
        ledger.append(result|dict(ix=j))
    np.testing.assert_array_equal(np.concatenate([r['ix']for r in ledger]),np.arange(len(through)))
    assert np.all(through<z['times'])
    return {k:np.concatenate([r[k]for r in ledger])for k in ('gain','delta','active','changed','scale')}


def arguments(t,target):
    z=combine(t);h=past(t);u=subset_(z,h['index'])
    assert u['end'].max()<min(target['times'])
    np.testing.assert_array_equal(h['ids'],u['ids'])
    a=amounts(h);truth=accepted(u,h)
    x=target['p'].mean(0)
    score=price(truth,x,h['p'])
    raw=evaluate_actions(u,h,np.ones_like(a))
    plain=price(raw,x,h['p'])
    return score,plain,a,truth


def decision(menu,available,score,raw):
    by=menu['options'];n=len(available)
    choose={k:reserve(score,by[k],available)for k in ALLAT}
    q=choose[TRUE];bought=q>=0
    for name in CROSS:
        book=menu['matched'][name]
        choose[name]=np.array([book[str(j)]if j>=0 else -1 for j in q],int)
    choose[SAME]=reserve(score,by[AUTO],bought,True)
    choose[FORCED]=reserve(score,by[TRUE],np.ones(n,bool),True)
    choose[SIMPLE]=reserve(raw,by[TRUE],available)
    assert set(choose)==set(ASK)
    for k in (*CROSS,SAME):np.testing.assert_array_equal(choose[k]>=0,bought)
    return choose


def screen(t,s):
    z=prior(t,s);n=len(z['ids']);available=possible(z)
    logs=[]
    if t in eligible():
        book=sheets()[t]
        v,w,a,d=arguments(t,z)
        plan=decision(book,available,v,w)
        for j,rule in enumerate(book['ids']):
            logs.append(dict(task=t,code=j,kind=rule['kind'],terms=' '.join(rule['terms']),
                    lower=float(a[j,0]),upper=float(a[j,1]),gain=float(d['gain'][:,j].sum()),
                    fixed=float(np.maximum(d['delta'][:,j],0.).sum()),broken=float(-np.minimum(d['delta'][:,j],0.).sum()),
                    count=int(d['active'][:,j].sum()),eligible=int(((v[:,j]>0)&available).sum())))
    else:
        v=w=np.empty((n,0))
        a=np.empty((0,2));plan={k:np.full(n,-1,int)for k in ASK}
    return dict(plan=plan,ids=z['ids'],v=v,w=w,a=a,possible=available),logs


def path(s):return STOCK/s/'order.json'


def spec(s):
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),trial=TRIAL,stage=s,
        training=sha(ARCHIVE),questions=sha(SHEET),history=metadata(s),checks=hypotheses(),
        old=sha(mark(COMP,s))if mark(COMP,s).exists()else None,
        dependencies=[sha(Path(v.__file__))for v in
           (alg,policy,value_incrementcontrol,value_replyorder,value_pressreader,value_trials)])


@lru_cache(2)
def orders(s):
    tic=monotonic();f=path(s);cfg=spec(s)
    if not f.exists():
        files={};summary=[]
        for t in TASKS:
            g=f.parent/(t+'_order.json');a=g.with_suffix('.npz')
            if not g.exists():
                plan,logs=screen(t,s)
                write_file(a,plan.pop('plan')|plan)
                publish(g,dict(spec=cfg,file=sha(a),logs=logs))
            r=read(g)
            assert cfg==r['spec']and r['file']==sha(a)
            files[t]=sha(g);summary+=r['logs']
            print(utc(),t,s,len(r['logs']),round(monotonic()-tic,1),flush=True)
        publish(f,dict(spec=cfg,files=files,table=table(f.with_suffix('.csv'),summary),utc=utc(),
                    seconds=monotonic()-tic))
    d=read(f)
    assert cfg==d['spec']and d['table']==sha(f.with_suffix('.csv'))
    return d


@lru_cache(14)
def reservation(t,s):
    f=path(s).parent/(t+'_order.json');a=f.with_suffix('.npz')
    assert sha(f)==orders(s)['files'][t]and sha(a)==read(f)['file']
    with np.load(a,allow_pickle=False)as g:r=dict(g)
    np.testing.assert_array_equal(r['ids'],prior(t,s)['ids'])
    return r


def facts(t,s):
    z=prior(t,s)
    if t not in eligible():
        d=np.zeros((len(z['ids']),0),int)
        return dict(x=np.zeros((*d.shape,z['p'].shape[-1])),seen=d.astype(bool),
              supported=d.astype(bool),scanned=d,qty=d,complete=d)
    before=combine(t);ids=sheets()[t]['ids']
    assert np.max(before['end'])<np.min(z['times'])
    names,entries=records(t);i=z['ix'];values=entries['value']
    g=update(before['p'].mean(0),before['y'],values[before['ix']],z['p'].mean(0),values[i],ids)
    scan=np.column_stack([entries['available'][i,r['idx'][0]]for r in ids])
    qty=np.broadcast_to([len(d['idx'])for d in ids],scan.shape)
    complete=np.column_stack([np.isfinite(values[i][:,r['idx']]).sum(1)for r in ids])
    assert np.all(g['known']<=complete)and not (g['hit']&(scan==0)).any()
    return dict(x=g['shift'],seen=complete>0,supported=g['hit'],scanned=scan,qty=qty,complete=complete)


def count(t,k,z,q,g,r):
    i=np.flatnonzero(q>=0);j=q[i]
    paid=len(j);hit=r['observed'][0]
    use=(r['p']!=z['p']).any((0,2))
    decision=(r['pred']!=z['pred']).any(0)
    assert not (decision&~use).any()and not (use&~hit).any()
    scans=g['scanned'][i,j];terms=g['qty'][i,j];actual=g['complete'][i,j]
    assert np.array_equal(actual>0,hit[i])
    return dict(task=t,arm=k,n=len(q),requests=paid,distinct=len(np.unique(j)),
            rows=int(scans.sum()),words=int(terms.sum()),reads=int((scans*terms).sum()),
            measurements=int(actual.sum()),missing=int(paid-hit.sum()),
            unsupported=int((hit[i]&~g['supported'][i,j]).sum()),
            unchanged=int((hit&~use).sum()),changed=int(use.sum()),flip=int(decision.sum()))


def suite(t,s):
    plan=reservation(t,s);z=prior(t,s);g=facts(t,s)
    u=starting(t,s);rows=[];controls={}
    for k in RUNS:
        q=plan[k if k in ASK else TRUE]
        mode=ALWAYS if k==SIMPLE else k
        d,_=prediction(z,q,g,plan['a'],mode)
        u[k]=d
        strict(z,d)
        rows.append(count(t,k,z,q,g,d))
        controls[k]=rows[-1]
    for k in MATCH:np.testing.assert_array_equal(u[k]['asked'],u[TRUE]['asked'])
    for k in (*CROSS,REDACT,ALWAYS):
        for key_ in ('rows','words','reads'):assert controls[k][key_]==controls[TRUE][key_]
    for k in (TERM,REDACT,ALWAYS):np.testing.assert_array_equal(u[k]['observed'],u[TRUE]['observed'])
    f=path(s).parent/(t+'_audit.json')
    if not f.exists():publish(f,rows)
    assert read(f)==rows
    return u


def seal(s):
    tic=monotonic()
    if s=='inference':evaluate(TRIAL,'mechanism',hypotheses());return
    orders(s)
    if s==CLOSE:assert mark(COMP,s).exists()
    freeze(TRIAL,s,orders(s)['spec']|dict(reservations=sha(path(s))),suite,False)
    f=path(s).parent/'counts.json'
    if not f.exists():
        rows=[r for t in TASKS for r in read(f.parent/(t+'_audit.json'))]
        publish(f,dict(predictions=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),rows),
            seconds=monotonic()-tic,utc=utc()))
    m=read(f)
    assert sha(mark(TRIAL,s))==m['predictions']and sha(f.with_suffix('.csv'))==m['table']
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'review','inference'));p.add_argument('--orders',action='store_true')
    a=p.parse_args()
    if a.orders:orders(a.stage)
    else:seal(a.stage)
