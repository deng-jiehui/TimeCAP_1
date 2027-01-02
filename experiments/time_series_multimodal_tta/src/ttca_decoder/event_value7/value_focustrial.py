"""Only changed policies draw new evidence. Existing controls reuse predictions and traces."""
from value_focuscost import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,combine,prior,eligible,TRAIN,EARLY,CLOSE,PRIMARY,PRIOR,
    REDACT,ALWAYS,starting,strict,mark,freeze,review_calibration,evaluate,reserve,result,pick,
    SCOPE,CACHE,PLANS,PROFILE,CATALOG,TOPIC,TEXT,KEY,META,SCHEME,EXTRA,TAG,memory,archive,ready,
    vectors,prices,out,plan,DEPTH,LEVELS,BOTH,NEITHER,NO_TOPIC,NO_WORD,
    SHUFFLED,FLIPPED,CONTROL,LEVEL_A,WRONG,FIRST,ADAPTED,FIXED,SAME_CUE,QUERY,AUTO,
    TARGET,FULL,EVERY,WILD,TOPIC_ONLY,FIRST_FOUND,GENERAL,ALL_PROVIDERS,PERMUTE,UNIT_SET,
    DIRECTION,LEARNED,TYPES,DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,CAP,CAP_AUTO,
    PLAIN_READ,NO_PAY,exact,MISSED,PREVIOUS,bids,possible,unique_int,reserve_force,time_table,read_reports,
    solve,method,serve,MAXIMUM,TOL,ENOUGH,PREMIUM,K,EPS)
from value_reachcontrast import similarities
from value_reachmenu import identity,ranked,maximal
import value_reachtrial as base,value_reachmenu as programs,value_reachcost as pricing
import value_reachread as model,value_reachcontrast as survey,value_reachwrite as writing
from value_refocus import (TRIAL,STOCK,MENU,menus,FIXED_RECEIPTS,FIX_REQUEST,FIX_NEGATE,FIX_FREE,FIX_CLASS,
          DIRECTED,SLOTS,ALSO)
from value_recurread import join
import value_refocus as choices
from value_focusread import PREPARED,ledger,training_data
import value_focusread as fits
from value_focuscost import (primary,further,orders,note,union,ARMS,ASSIGN,CARRY,HISTORY,fixed as booked)
import value_focuscost as ticket,value_trials
from value_reachtrial import probe,seen,TOP,MISPAIRED

RUN=STOCK/'responses'


def news(t,z,d,s):
    if t not in eligible():
        n=np.empty((len(z['ix']),0),int);m=n.astype(bool)
        u=dict(x=np.empty((*n.shape,z['p'].shape[-1])),seen=m,bill=n,known=n,latest=n,ready=m,
            receipt=n,support=n,a=np.empty((0,2)))
        return {k:u for k in (*TYPES,MISSED)},0
    program=menus()[t]['form'];take=union(d,len(program))
    info=read_reports(t,z,program,take)
    a=combine(t);train=training_data(t)['signal']
    assert a['end'].max()<z['times'].min()
    shown=take&info['seen']
    tab=dict(seen=shown,bill=info['bill'],known=shown.astype(int),
       receipt=np.where(take,info['source'][None],-1),support=info['support'],
       latest=np.where(shown,np.maximum(a['end'].max(),info['latest']),0))
    assert (tab['latest']<z['times'][:,None]).all()
    primary_=np.zeros_like(take)
    order=d[BOTH];j=np.flatnonzero(order>=0);primary_[j,order[j]]=True
    alternate=read_reports(t,z,program,primary_,MISPAIRED)
    for k in ('bill','known','latest'):np.testing.assert_equal(info[k],alternate[k])
    out={}
    for kind in (*TYPES,MISSED):
        signal=alternate['signal']if kind==MISSED else info['signal']
        mode=LEARNED if kind==LEARNED else DIRECTION
        x=np.zeros((*shown.shape,z['p'].shape[-1]))
        valid=np.zeros_like(shown)
        use=np.isfinite(signal).any(0)
        if use.any():
            sub=[op for op,j in zip(program,use)if j]
            x[:,use],valid[:,use]=solve(t,a,z,sub,train[:,use],signal[:,use],mode)
        assert not np.any(valid&~shown)and not np.any(x[~valid])
        out[kind]=tab|dict(x=x,ready=valid,a=ledger(t,mode)['scale'])
    return out,info['purchases']


def serve(t,z,d,g,arm):
    key=method(arm)
    q=d[key];mode=arm if arm in (REDACT,ALWAYS)else ALWAYS if arm==NO_PAY else BOTH
    clip=None
    if arm in (CAP,CAP_AUTO):
        clip=seen(d[BOTH],g,'seen')&seen(d[DAY_AUTO],g,'seen')
    v,c,h=probe(z,q,g,g['a'],TOP,mode,limit=clip)
    strict(z,v)
    src=np.where(q>=0,seen(q,g,'receipt'),-1)
    size=seen(q,g,'support');got=h['hits']>0
    assert not np.any((~got|~h['seen'])&h['modified'])
    assert np.all(h['latest']<z['times'])
    h.update(receipt=src,support=size,same_cost_available=d['matched'])
    c.update(task=t,arm=arm,words=0,witness_estimates=int(size.sum()),distinct=len(np.unique(src[got])),
       substitution=int(d['matched'].sum())if arm==FIX else 0,raw_shown=0 if mode==REDACT else int(h['seen'].sum()))
    return v,c,h


def setting(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),method=TRIAL,stage=s,
            menu=sha(MENU),archive=sha(PLANS),requests=sha(note(s)),hypotheses=primary(),
            secondary=further(),arms=list(ARMS),previous=sha(PREPARED),
            old=sha(mark(base.TRIAL,s)),ledger=sha(base.RUN/s/'complete.json'),
            modules=[sha(Path(m.__file__))for m in (choices,fits,base,programs,ticket,model,value_trials)])


def old(t,s,z):
    root=base.RUN/s;f=root/(t+'.json')
    info=read(root/'complete.json');d=read(f)
    assert sha(f)==info['files'][t]and sha(f.with_suffix('.npz'))==d['file']
    old_=result(base.TRIAL,t,s)
    np.testing.assert_equal(old_['ids'],z['ids'])
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as x:
        np.testing.assert_equal(x['ids'],z['ids'])
        traces={k:{m:x[m][j]for m in x.files if m not in ('arms','ids')}
                for j,k in enumerate(x['arms'])if k in (*CARRY,BOTH)}
    return old_,traces,{r['arm']:r for r in d['rows']}


def suite(t,s):
    z=prior(t,s);d=booked(t,s);scores=starting(t,s)
    previous,logs,records=old(t,s,z)
    assert set(scores).isdisjoint(ARMS)
    for k,v in ((DIRECTED,BOTH),(HISTORY,FIX)):scores[k]=pick(previous,v)
    if s==CLOSE:scores[PREVIOUS]=pick(previous,PREVIOUS)
    g,purchases=news(t,z,d,s);rows=[];traces={}
    for k in ARMS:
        if k in CARRY:
            scores[k]=pick(previous,k)
            traces[k]=logs[k];rows.append(records[k])
            np.testing.assert_equal(traces[k]['q'],d[k])
            continue
        kind=MISSED if k==MISSED else LEARNED if k in (SIMPLE,FREE,LEARNED_DAY,PLAIN_READ,FIX_FREE)else DIRECTION
        v,c,h=serve(t,z,d,g[kind],k)
        scores[k]=v;rows.append(c);traces[k]=h
    for k in FIXED_RECEIPTS:
        for label in ('cost','hits','untaken','receipt'):
            np.testing.assert_equal(traces[k][label],logs[BOTH][label])
    for name in ('pred','p'):np.testing.assert_equal(scores[REDACT][name],z[name])
    for k in (FIX,REDACT,ALWAYS,PLAIN_READ,WRONG,FIRST,PERMUTE,FIXED,MISSED):
        for label in ('cost','hits','untaken'):
            np.testing.assert_equal(traces[k][label],traces[BOTH][label])
    for k in (FIXED,PERMUTE,WRONG,FIRST,CONTROL):
        mask=d[k]>=0
        np.testing.assert_equal(traces[k]['receipt'][mask],traces[BOTH]['receipt'][mask])
    np.testing.assert_equal(traces[CAP]['seen'],traces[CAP_AUTO]['seen'])
    for k in (CAP,CAP_AUTO,DAY_AUTO,LEARNED_DAY):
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
    tic=monotonic();orders(s);cfg=setting(s)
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
